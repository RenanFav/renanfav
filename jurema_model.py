"""
Wrapper para o modelo LLM Jurema.

Features:
- Lazy loading otimizado
- Suporte a quantização (8-bit, 4-bit)
- Streaming de resposta
- Controle de recursos (GPU/CPU)
- Timeout configurável
"""

import gc
from dataclasses import dataclass
from typing import Any, Generator, Optional

import torch

from config import get_settings
from exceptions import LLMGenerationError, LLMLoadError, LLMTimeoutError
from logger import get_logger, log_operation, log_performance

logger = get_logger(__name__)


@dataclass
class GenerationConfig:
    """Configuração para geração de texto."""
    
    max_new_tokens: int = 2048
    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    

@dataclass
class ModelInfo:
    """Informações sobre o modelo carregado."""
    
    model_id: str
    device: str
    dtype: str
    quantization: Optional[str]
    memory_footprint_mb: float


class JuremaLLM:
    """
    Wrapper para o modelo Jurema LLM.
    
    Implementa lazy loading e gerenciamento de recursos.
    """
    
    def __init__(
        self,
        model_id: Optional[str] = None,
        device_map: Optional[str] = None,
        load_in_8bit: Optional[bool] = None,
        load_in_4bit: Optional[bool] = None
    ):
        """
        Inicializa o wrapper do LLM.
        
        Args:
            model_id: ID do modelo no HuggingFace (usa config se None)
            device_map: Mapeamento de dispositivo
            load_in_8bit: Carregar em 8-bit
            load_in_4bit: Carregar em 4-bit
        """
        self._settings = get_settings().llm
        
        self._model_id = model_id or self._settings.model_id
        self._device_map = device_map or self._settings.device_map
        self._load_in_8bit = load_in_8bit if load_in_8bit is not None else self._settings.load_in_8bit
        self._load_in_4bit = load_in_4bit if load_in_4bit is not None else self._settings.load_in_4bit
        
        # Estado
        self._model = None
        self._tokenizer = None
        self._pipeline = None
        self._model_info: Optional[ModelInfo] = None
    
    @property
    def is_loaded(self) -> bool:
        """Verifica se o modelo está carregado."""
        return self._model is not None
    
    @property
    def device(self) -> str:
        """Retorna o dispositivo atual."""
        if not self.is_loaded:
            return "not_loaded"
        return str(next(self._model.parameters()).device)
    
    def _get_quantization_config(self):
        """Retorna configuração de quantização se aplicável."""
        if not (self._load_in_8bit or self._load_in_4bit):
            return None
        
        try:
            from transformers import BitsAndBytesConfig
            
            if self._load_in_4bit:
                return BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True
                )
            elif self._load_in_8bit:
                return BitsAndBytesConfig(load_in_8bit=True)
                
        except ImportError:
            logger.warning("bitsandbytes não instalado. Carregando sem quantização.")
            return None
        
        return None
    
    def load(self) -> None:
        """Carrega o modelo em memória."""
        if self.is_loaded:
            logger.warning("Modelo já está carregado")
            return
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            
            with log_operation(logger, "carregar_llm", model=self._model_id):
                # Determinar dtype
                if torch.cuda.is_available():
                    dtype = torch.float16
                    logger.info(f"GPU disponível: {torch.cuda.get_device_name()}")
                else:
                    dtype = torch.float32
                    logger.info("Usando CPU (pode ser lento)")
                
                # Carregar tokenizer
                logger.info(f"Carregando tokenizer: {self._model_id}")
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self._model_id,
                    trust_remote_code=True
                )
                
                # Configurar padding
                if self._tokenizer.pad_token is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token
                
                # Carregar modelo
                logger.info(f"Carregando modelo: {self._model_id}")
                quantization_config = self._get_quantization_config()
                
                model_kwargs = {
                    "device_map": self._device_map,
                    "trust_remote_code": True,
                }
                
                if quantization_config:
                    model_kwargs["quantization_config"] = quantization_config
                    quant_type = "4-bit" if self._load_in_4bit else "8-bit"
                    logger.info(f"Usando quantização: {quant_type}")
                else:
                    model_kwargs["torch_dtype"] = dtype
                
                self._model = AutoModelForCausalLM.from_pretrained(
                    self._model_id,
                    **model_kwargs
                )
                
                # Criar pipeline
                self._pipeline = pipeline(
                    "text-generation",
                    model=self._model,
                    tokenizer=self._tokenizer,
                )
                
                # Calcular uso de memória
                if torch.cuda.is_available():
                    memory_mb = torch.cuda.memory_allocated() / 1024 / 1024
                else:
                    # Estimativa aproximada para CPU
                    memory_mb = sum(p.numel() * p.element_size() for p in self._model.parameters()) / 1024 / 1024
                
                self._model_info = ModelInfo(
                    model_id=self._model_id,
                    device=self.device,
                    dtype=str(dtype),
                    quantization="4-bit" if self._load_in_4bit else ("8-bit" if self._load_in_8bit else None),
                    memory_footprint_mb=memory_mb
                )
                
                logger.info(f"Modelo carregado! Memória: {memory_mb:.1f}MB")
                
        except Exception as e:
            raise LLMLoadError(self._model_id, cause=e)
    
    def unload(self) -> None:
        """Descarrega o modelo da memória."""
        if not self.is_loaded:
            return
        
        logger.info("Descarregando modelo...")
        
        del self._pipeline
        del self._model
        del self._tokenizer
        
        self._pipeline = None
        self._model = None
        self._tokenizer = None
        self._model_info = None
        
        # Limpar cache CUDA
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        gc.collect()
        logger.info("Modelo descarregado")
    
    def _ensure_loaded(self) -> None:
        """Garante que o modelo está carregado."""
        if not self.is_loaded:
            self.load()
    
    @log_performance(logger, "llm_generate")
    def generate(
        self,
        messages: list[dict[str, str]],
        config: Optional[GenerationConfig] = None,
        **kwargs: Any
    ) -> str:
        """
        Gera resposta baseada em mensagens de chat.
        
        Args:
            messages: Lista de mensagens no formato [{"role": "...", "content": "..."}]
            config: Configuração de geração
            **kwargs: Parâmetros adicionais para geração
        
        Returns:
            Texto gerado
        
        Raises:
            LLMGenerationError: Se falhar ao gerar
        """
        self._ensure_loaded()
        
        if config is None:
            config = GenerationConfig(
                max_new_tokens=self._settings.max_new_tokens,
                temperature=self._settings.temperature,
                top_p=self._settings.top_p
            )
        
        try:
            # Aplicar template de chat
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Gerar
            outputs = self._pipeline(
                prompt,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.do_sample,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                pad_token_id=self._tokenizer.pad_token_id,
                return_full_text=False,
                **kwargs
            )
            
            generated_text = outputs[0]["generated_text"]
            
            # Limpar resposta
            return generated_text.strip()
            
        except Exception as e:
            raise LLMGenerationError(cause=e)
    
    def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        """
        Gera resposta em streaming.
        
        Args:
            messages: Lista de mensagens
            config: Configuração de geração
        
        Yields:
            Tokens gerados
        """
        self._ensure_loaded()
        
        if config is None:
            config = GenerationConfig(
                max_new_tokens=self._settings.max_new_tokens,
                temperature=self._settings.temperature,
                top_p=self._settings.top_p
            )
        
        try:
            from transformers import TextIteratorStreamer
            from threading import Thread
            
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
            
            streamer = TextIteratorStreamer(
                self._tokenizer,
                skip_prompt=True,
                skip_special_tokens=True
            )
            
            generation_kwargs = {
                **inputs,
                "streamer": streamer,
                "max_new_tokens": config.max_new_tokens,
                "do_sample": config.do_sample,
                "temperature": config.temperature,
                "top_p": config.top_p,
                "pad_token_id": self._tokenizer.pad_token_id,
            }
            
            thread = Thread(target=self._model.generate, kwargs=generation_kwargs)
            thread.start()
            
            for text in streamer:
                yield text
            
            thread.join()
            
        except Exception as e:
            raise LLMGenerationError(cause=e)
    
    def get_info(self) -> Optional[ModelInfo]:
        """Retorna informações do modelo."""
        return self._model_info


# Instância global
_llm: Optional[JuremaLLM] = None


def get_llm() -> JuremaLLM:
    """Retorna instância singleton do LLM."""
    global _llm
    if _llm is None:
        _llm = JuremaLLM()
    return _llm


def generate_response(messages: list[dict[str, str]], **kwargs) -> str:
    """Função de conveniência para geração."""
    return get_llm().generate(messages, **kwargs)
