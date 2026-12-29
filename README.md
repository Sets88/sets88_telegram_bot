Personal Telegram bot with a comprehensive AI assistant platform:

## 🤖 AI Model Support
- **OpenAI Models**: GPT-4, GPT-5, O3, O4-mini, DALL-E, Whisper, TTS
- **Anthropic Models**: Claude 3/3.5, Claude Haiku/Sonnet/Opus 4.x series
- **Local Models via Ollama**: Qwen, Gemma, open-source GPT models
- **Replicate Models**: FLUX 3.1, Nano Banana 3, GPT Image 2, Seedream, Veo 3.1, Seedance, Lyria and others, in the menu and as tools of LLM

## 🛠️ Advanced Features
- **Function Calling & Tools**: LLM models can call functions, generate images, search web
- **Telegram Features**: Streaming answers with a stop button, rich messages, interactive charts and HTML widgets, questions about a replied message, quote or photo, each can be turned off per user
- **Capabilities**: one menu where every user switches Interests, reading of web pages, the app creator, images, video, music and memory, and chooses models for media
- **Memory System**: AI remembers user preferences and information across conversations
- **Video and Music Generation**: Google Veo 3.1, Seedance 2.6, Gemini Omni, Lyria 4, ElevenLabs Music and MiniMax songs, covers of your own audio
- **Voice Processing**: Speech-to-text with Whisper, GPT-4o Transcribe, ElevenLabs Scribe or Gemini, text-to-speech with MiniMax, Gemini 3.8, ElevenLabs and Grok, the models are chosen in Capabilities. They work through Replicate, OpenAI or OpenRouter (names with `or/`), all of them are in `lib/speech_models.py`
- **Greek Learning App**: exercises, cards, quizzes, a dungeon game and conversations by voice with corrections and pronunciation hints
- **Image Analysis**: Upload and analyze images with AI
- **QR codes**: links, contacts, Wi-Fi, phone numbers, SMS, emails, places, events or any text. Codes are made by the bot itself, just ask for one
- **Illustrated answers**: the model can put its drawings, charts, your photos and pictures from the internet (posters, covers) between paragraphs of a rich message
- **Documents**: PDF is read by the model itself (models with 📄), Word, Excel, text files and code are turned into a text for any model
- **Interests**: an agent which works with your account in the Interests app (games, movies, books, links and notes), every user sets their own API token in Capabilities. Set `INTERESTS_BASE_URL` in `config.json`
- **Permissions System**: Granular access control per user and feature
- **17 AI Personas**: Specialized roles from IT Expert to Stand-up Comedian, and your own ones with a prompt, model and other parameters, they can be exported to JSON and imported
- **Video Downloads**: Support for various video hosting platforms

## 🌐 Web App Builder
The bot can generate and host fully functional web applications directly in Telegram:
- Just describe what you want in plain language — the bot produces a complete self-contained HTML/JS/CSS app
- Apps open as **Telegram Mini Apps** inside the chat — no external browser needed
- Iterate with follow-up messages: "add a dark theme", "export to CSV", "show a bar chart"
- Built-in REST APIs available to apps running in the browser:
  - `POST /api/llm` — call any LLM on behalf of the current user
  - `POST /api/replicate` — run image/video generation models
  - `GET /api/models` — list models the user is allowed to use
- Apps can be shared with other users via a Telegram deep-link
- Manage created apps via **📱 My Web Apps** in the main menu

**Example prompts:**
```
Create a dark-themed calculator
Make a habit tracker with weekly stats chart
Build a quiz app about world capitals with 10 questions
Create an AI text summariser that calls the bot's LLM API
```

### Setup (Optional)
To enable the Web App Builder, configure the following in `config.json`:
- `WEBAPP_BASE_URL` — publicly accessible base URL where the server is reachable (e.g. `https://mybot.example.com`)
- `WEBAPP_PORT` — port for the built-in aiohttp server (default: `8180`)

# Here are a few simple steps to set it up

1. Clone the repository onto the server
2. Copy the config.json.example file to config.json
3. Register a Telegram bot
    - Send the command /newbot to the @BotFather bot
    - Enter the bot's name
    - Save the received token in config.json -> TELEGRAM_TOKEN
4. Add the Telegram user IDs of users who will have access to the bot to config.json -> ALLOWED_USER_IDS
   - Format: `{"user_id": "Display Name", ...}`
   - To get your Telegram user ID, message @userinfobot or @getmyid_bot on Telegram
   - Example: `"ALLOWED_USER_IDS": {"123456789": "John Doe", "987654321": "Jane"}`

## If you need to use OpenAi(Optional):

5. Get the key from OpenAi:
    - Register at https://platform.openai.com/signup
    - Create a key at https://platform.openai.com/api-keys
    - Save the received key in config.json -> OPENAI_API_KEY

## If you need to use Anthropic Claude models(Optional):

6. Get the key from Anthropic:
    - Register at https://console.anthropic.com/
    - Create a key at https://console.anthropic.com/account/keys
    - Save the received key in config.json -> ANTHROPIC_API_KEY

## If you need to use replicate models(Optional):

7. Get the key from replicate:
    - Register at https://replicate.com/signin
    - Create a key at https://replicate.com/account/api-tokens
    - Save the received key in config.json -> REPLICATE_API_KEY

## If you need to use local Ollama models(Optional):

8. Install and configure Ollama:
    - Download from https://ollama.ai/download
    - Pull desired models: `ollama pull qwen3:32b`
    - Set OLLAMA_HOST in config.json (default: http://localhost:11434)

## Permissions Configuration(Optional):

9. Configure user permissions in config.json -> USER_PERMISSIONS:
    - Use user's Telegram ID as the key (must match ALLOWED_USER_IDS)
    - Set `is_admin`, `can_use_tools`, `can_use_ollama_llm_models` per user
    - The `default` key provides fallback permissions for users without specific settings
    - Control access to specific features and models
    - `can_use_live_calls` allows voice calls with Gemini Live, Grok Voice and GPT-Live through OpenRouter, about $0.05-0.08 per minute. The length of a call is limited by `LIVE_CALL_MAX_MINUTES`. The call uses the role, memory and tools of the chat, its text is shown in the chat, and messages and photos sent there during the call go to the live model. A reverse proxy in front of the bot has to pass WebSocket connections of `/call/api/ws`. "Model of the chat" in the list of a call is the model chosen in the chat: it uses its tools itself, the models for recognition and voice in calls are chosen in Capabilities, the language on the page of the call is for the greeting and for the pronunciation of ElevenLabs on Replicate (the language of Telegram by default), [Jev](https://openrouter.ai/typesafe/jev-1.16) decides whether the user has finished or interrupts, and the answer is read aloud, It answers in about 2-5 seconds, slower than live models. Models of Replicate can be chosen for recognition and voice too: they are slower, but such calls work without OpenRouter, only without Jev the answer always comes 2.5 seconds after a pause. A role can have its own notes for Jev and its own longest pause, for example for those who speak slowly in a foreign language: "Gr Teacher" waits up to 10 seconds. Models which listen to recordings get the voice itself
    - Users who are not admins can make a limited number of images, videos, songs and speech files a day in the chat, in the menu of Replicate and in web apps, see `MEDIA_DAILY_LIMITS` in config.json. `media_daily_limits` in the permissions of a user changes it only for them. The limits do not cover voice calls, voice messages and the Greek app
    - Example: `"USER_PERMISSIONS": {"123456789": {"is_admin": true}, "default": {"is_admin": false}}`

10. Install dependencies, and start the bot by running the command:

```run.sh```

![How it looks](/images/bot_screenshot.png)
![How it looks](/images/bot_screenshot3.png)
![How it looks](/images/bot_screenshot2.png)
