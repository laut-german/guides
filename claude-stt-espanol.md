# Claude STT en español con mlx-whisper

Guía para configurar el plugin `claude-stt` en Claude Code con soporte de español y transcripción rápida mediante mlx-whisper en Apple Silicon.

---

## Requisitos previos

- macOS con Apple Silicon (M1/M2/M3)
- Claude Code instalado
- Python 3.10+

---

## 1. Instalar el plugin

Desde Claude Code, ejecutar los siguientes slash commands:

```
/plugin marketplace add jarrodwatts/claude-stt
/plugin install claude-stt
```

Reiniciar Claude Code cuando lo pida.

---

## 2. Setup inicial

Ejecutar el comando de setup:

```
/claude-stt:setup
```

El script instala dependencias, descarga el modelo de voz (Moonshine) y arranca el daemon.

> **Bug conocido en v0.1.0:** el setup falla con `TypeError: Object of type 'NoneType' is not TOML serializable` al guardar la configuración. Ver sección de fixes más abajo.

---

## 3. Cambiar el motor a Whisper (soporte de español)

El motor por defecto (Moonshine) solo entiende inglés. Para español hay que cambiar a Whisper.

### 3.1 Instalar faster-whisper y mlx-whisper

```bash
PLUGIN_DIR=$(ls -d ~/.claude/plugins/cache/jarrodwatts-claude-stt/claude-stt/*/ | sort -V | tail -1)
PYTHON="$PLUGIN_DIR/.venv/bin/python"

$PYTHON -m ensurepip --upgrade
$PYTHON -m pip install faster-whisper mlx-whisper
```

### 3.2 Cambiar el motor en la configuración

Editar `~/.claude/plugins/claude-stt/config.toml`:

```toml
[claude-stt]
engine = "whisper"
whisper_model = "small"
```

---

## 4. Parchear el engine para usar mlx-whisper

`mlx-whisper` usa la Neural Engine de Apple Silicon y es ~4x más rápido que faster-whisper en CPU (~480ms vs ~2s). Hay que reemplazar el engine de whisper del plugin con una versión que lo soporte.

Sustituir el contenido de `$PLUGIN_DIR/src/claude_stt/engines/whisper.py`:

```python
"""Whisper STT engine - uses mlx-whisper on Apple Silicon, faster-whisper elsewhere."""

from __future__ import annotations

import logging
import os
import platform
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Try mlx-whisper first (Apple Silicon, much faster)
_mlx_available = False
try:
    if platform.machine() == "arm64" and platform.system() == "Darwin":
        import mlx_whisper as _mlx_whisper
        _mlx_available = True
except ImportError:
    pass

# Fallback: faster-whisper (CPU, any platform)
_whisper_available = False
_WhisperModel = None
try:
    from faster_whisper import WhisperModel as _WhisperModel
    _whisper_available = True
except ImportError:
    pass

# Los repos de mlx-community llevan el sufijo -mlx (excepto tiny)
_MLX_MODEL_MAP = {
    "tiny": "mlx-community/whisper-tiny",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large": "mlx-community/whisper-large-v3-mlx",
    "large-v2": "mlx-community/whisper-large-v2-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
}


class WhisperEngine:
    def __init__(self, model_name: str = "small", device=None, compute_type=None):
        self.model_name = model_name
        self.device = device or os.environ.get("CLAUDE_STT_WHISPER_DEVICE", "cpu")
        self.compute_type = compute_type or os.environ.get("CLAUDE_STT_WHISPER_COMPUTE_TYPE", "int8")
        self._model = None
        self._use_mlx = _mlx_available

    def is_available(self):
        return _mlx_available or _whisper_available

    def load_model(self):
        if self._model is not None:
            return True
        if self._use_mlx:
            mlx_repo = _MLX_MODEL_MAP.get(self.model_name, self.model_name)
            self._model = mlx_repo
            logger.info("Using mlx-whisper with model: %s", mlx_repo)
            return True
        if _whisper_available:
            try:
                self._model = _WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
                logger.info("Using faster-whisper with model: %s", self.model_name)
                return True
            except Exception:
                logger.exception("Failed to load faster-whisper model")
        return False

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if not self.load_model():
            return ""
        try:
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            if self._use_mlx:
                result = _mlx_whisper.transcribe(audio, path_or_hf_repo=self._model)
                return result.get("text", "").strip()
            else:
                segments, _ = self._model.transcribe(audio)
                return " ".join(s.text.strip() for s in segments).strip()
        except Exception:
            logger.exception("Whisper transcription failed")
            return ""
```

> **Nota importante:** el repo de HuggingFace para `whisper-small` en mlx-community es `mlx-community/whisper-small-mlx` (con sufijo `-mlx`). Sin el sufijo da error 401.

---

## 5. Fix del bug de configuración (v0.1.0)

El setup falla porque `audio_device=None` no es serializable en TOML. Fix en `$PLUGIN_DIR/src/claude_stt/config.py`, método `save()`:

Cambiar el bloque que construye `data`:

```python
# ANTES (falla si audio_device es None)
data = {
    "claude-stt": {
        ...
        "audio_device": self.audio_device,  # None no es válido en TOML
        ...
    }
}

# DESPUÉS
stt_section = {
    "hotkey": self.hotkey,
    "mode": self.mode,
    "engine": self.engine,
    "moonshine_model": self.moonshine_model,
    "whisper_model": self.whisper_model,
    "sample_rate": self.sample_rate,
    "max_recording_seconds": self.max_recording_seconds,
    "output_mode": self.output_mode,
    "sound_effects": self.sound_effects,
}
if self.audio_device is not None:
    stt_section["audio_device"] = self.audio_device
data = {"claude-stt": stt_section}
```

---

## 6. Script para persistir los patches tras actualizaciones

Los cambios anteriores están en el directorio de caché del plugin y se perderían con una actualización. Para evitarlo, guardar los archivos parcheados en `~/.claude/plugins/claude-stt/patches/` y usar este script:

```bash
# ~/.claude/plugins/claude-stt/apply-patches.sh

PLUGIN_DIR=$(ls -d ~/.claude/plugins/cache/jarrodwatts-claude-stt/claude-stt/*/ | sort -V | tail -1)
PATCHES_DIR="$(dirname "$0")/patches"
PYTHON="$PLUGIN_DIR/.venv/bin/python"

$PYTHON -m ensurepip --upgrade -q 2>/dev/null || true
$PYTHON -m pip install -q faster-whisper mlx-whisper

cp "$PATCHES_DIR/whisper.py" "$PLUGIN_DIR/src/claude_stt/engines/whisper.py"
cp "$PATCHES_DIR/config.py"  "$PLUGIN_DIR/src/claude_stt/config.py"
find "$PLUGIN_DIR/src/claude_stt" -name "*.pyc" -delete 2>/dev/null || true

echo "Patches applied. Restart the daemon with /claude-stt:stop and /claude-stt:start"
```

Ejecutar tras cada actualización del plugin:

```bash
bash ~/.claude/plugins/claude-stt/apply-patches.sh
```

---

## 7. Reiniciar el daemon

```
/claude-stt:stop
/claude-stt:start
```

O desde terminal:

```bash
EXEC="~/.claude/plugins/cache/jarrodwatts-claude-stt/claude-stt/0.1.0/scripts/exec.py"
python3 $EXEC -m claude_stt.daemon stop
python3 $EXEC -m claude_stt.daemon start --background
```

---

## Uso

| Acción | Hotkey |
|---|---|
| Iniciar grabación | `ctrl+shift+space` |
| Parar y transcribir | `ctrl+shift+space` |

El texto transcrito se inyecta directamente donde esté el cursor.

---

## Rendimiento (Apple Silicon M-series)

| Motor | Modelo | Idiomas | Latencia aprox. |
|---|---|---|---|
| Moonshine | base | Solo inglés | ~150ms |
| faster-whisper (CPU) | small | 99+ idiomas | ~2s |
| **mlx-whisper** | **small** | **99+ idiomas** | **~480ms** |

---

## Verificar estado

```
/claude-stt:status
```
