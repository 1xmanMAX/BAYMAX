# BAYMAX

Vigila la puerta de casa con una cámara Wi-Fi. Todo se procesa en tu ordenador.

1. **Movimiento.** Si nada se mueve, casi no gasta CPU.
2. **Personas.** Dibuja un rectángulo sobre cada una y la sigue.
3. **Zona.** Si el centro de la persona está en la zona que dibujaste, cuenta sus segundos.
4. **Rostro.** Dice si es alguien de casa o un desconocido.
5. **Aviso.** Si pasa el tiempo límite: foto a Telegram, vídeo y, si quieres, altavoz.
6. **Historial.** Guarda quién entra y sale y a qué hora, y lo muestra en un panel web.

## Instalación

Necesitas Python 3.11 o más nuevo.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
cp config.ejemplo.toml config.toml
```

```bash
cp .env.ejemplo .env
```

Escribe una contraseña en `BAYMAX_CLAVE_PANEL` dentro de `.env`. Luego:

```bash
.venv/bin/python -m baymax vigilar
```

Abre <http://localhost:8080> con el usuario `baymax` y tu contraseña. En Windows, usa
`.venv\Scripts\python` en lugar de `.venv/bin/python`.

**Sin cámara todavía:** `BAYMAX_CAMARA=0` usa la webcam. También vale la ruta de un vídeo.

## Puesta en marcha

- **Zona y puerta.** Dibújalas en el panel. La zona es donde se cuentan los segundos: deja
  fuera la puerta del vecino. La puerta es el hueco por donde la gente aparece y desaparece;
  sin ella no se distinguen entradas de salidas.
- **Gente de casa.** Crea una carpeta por persona, `datos/personas/Ana/`, con 3 a 5 fotos de
  frente y con distinta luz. Reinicia BAYMAX. Pide permiso a cada persona.
- **Telegram.** Habla con `@BotFather`, crea un bot y copia su token en `.env`. Escribe algo a
  tu bot y abre `https://api.telegram.org/bot<TOKEN>/getUpdates`: el número de `chat.id` va en
  `BAYMAX_TELEGRAM_CHAT`. Compruébalo con `python -m baymax probar-aviso`.
- **Reglas.** Horarios y tiempos se cambian en `config.toml`.
- **Ver el panel en el móvil.** Pon `direccion = "0.0.0.0"` en `config.toml`. No abras el
  puerto a internet: para entrar desde fuera usa una VPN.

Para probar tus reglas con una grabación, como si fueran las 3 de la mañana:

```bash
.venv/bin/python -m baymax video grabacion.mp4 --hora 03:00
```

## Preguntarle a Hermes

[Hermes](https://github.com/NousResearch/hermes-agent) es un asistente de código abierto que
habla por Telegram. BAYMAX se conecta a él para responder preguntas como "¿quién estuvo anoche
en la puerta?", "¿a qué hora suele llegar Ana?" o "mándame una foto de la puerta".

1. Instala Hermes con las instrucciones de su página, en este mismo ordenador, y elige un modelo.
2. Conéctalo a tu Telegram con `hermes gateway setup`. Puede usar **el mismo bot** que BAYMAX:
   así avisos y preguntas quedan en un solo chat. Pon tu número en `TELEGRAM_ALLOWED_USERS`
   para que nadie más pueda preguntarle.
3. Ejecuta esto, y luego el comando que te muestre:

```bash
.venv/bin/python -m baymax hermes
```

Hermes solo puede **leer** a través de BAYMAX: no puede apagar la vigilancia ni borrar el
historial con este conector. Los avisos salen directos de BAYMAX, aunque Hermes esté parado.

**Privacidad:** las respuestas y las fotos que pidas pasan por el modelo de IA que elijas en
Hermes. Si no quieres que salgan de casa, usa un modelo local. Para no compartir fotos nunca,
desmarca `foto_actual` y `fotos_de_avisos` con `hermes mcp configure baymax`.

El conector usa el estándar MCP, así que también sirve para otros asistentes compatibles.

## Elegir la cámara

Imprescindible: **RTSP**, visión nocturna y IP65 si va a la intemperie. Para hablar por ella,
que go2rtc admita su audio bidireccional. Las cámaras a batería no suelen dar RTSP continuo.
Colócala a la altura del rostro o poco más: desde muy arriba el reconocimiento falla.

## Límites

- El reconocimiento facial puede fallar y se puede engañar con una foto. Úsalo para decidir
  avisos, **no para abrir la puerta**.
- "Entrada" y "salida" se deducen de dónde aparece y desaparece la persona. Si dos se cruzan
  justo en la puerta, se puede equivocar.
- Si alguien se va más de 8 segundos y vuelve, cuenta como visita nueva.

## Proyectos abiertos

| Proyecto | Licencia | Decisión |
|---|---|---|
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache 2.0 | **En uso**: detecta personas |
| [YuNet y SFace](https://github.com/opencv/opencv_zoo) | MIT y Apache 2.0 | **En uso**: rostros |
| [Hermes](https://github.com/NousResearch/hermes-agent) | MIT | **En uso** (opcional): asistente por Telegram |
| [go2rtc](https://github.com/AlexxIT/go2rtc) | MIT | **Siguiente**: hablar por el altavoz de la cámara (Tapo, Xiaomi, Tuya...) |
| [ESPectre](https://github.com/francescopace/espectre) | GPL 3 | **Después**: movimiento por Wi-Fi con una placa ESP32. No cuenta ni identifica personas |
| [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) | Apache 2.0 | **Después**: detectar fotos falsas |
| [Frigate](https://github.com/blakeblackshear/frigate) | MIT | Alternativa completa ya hecha; referencia de ideas |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | AGPL 3 | Descartado: obliga a publicar tu código si lo distribuyes u ofreces como servicio |
| [InsightFace](https://github.com/deepinsight/insightface) | Modelos no comerciales | Descartado: no podrías vender el sistema |

## Pruebas

```bash
.venv/bin/pip install pytest
```

```bash
.venv/bin/python -m pytest
```
