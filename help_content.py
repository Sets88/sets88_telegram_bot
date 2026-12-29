HELP_CONTENT = """
🤖 **Bot Settings Description**

**✨ Telegram features** - How answers are shown
• Streaming, rich messages, charts and HTML widgets, each can be turned off
• Reply to a message, its quoted part or a photo to ask about it
• Send an audio file or reply to it to make a cover or a song from it
• Ask for a QR code: a link, contact, Wi-Fi, text

**🛠 Capabilities** - What the model can do and its settings
• Interests, web pages, app creator, images, video, music and memory, each can be switched off, nothing is deleted
• Which models draw, make videos and music, speak and recognize speech by default
• The speech model also reads aloud in the Greek app, the recognition model also reads your voice messages
• To use another model once, name it in your message

**🎯 One Off** - One-time message mode
• ✅ Enabled: Each message is processed independently without previous context
• ❌ Disabled: Bot remembers entire conversation history and responds in context

**📤 Send upon command** - Manual send mode  
• ✅ Enabled: Messages are not sent automatically, need to press "Send" button
• ❌ Disabled: Messages are processed immediately after sending

**🔢 Max tokens** - Maximum tokens in response
• Limits AI response length (typically 1 token ≈ 0.75 words)
• Recommended values: 1024-4096 for normal conversation

**🏁 Set system prompt** - System prompt
• Defines AI behavior and role
• You can set custom instructions for the bot

**🧹 Clean conversation** - Clear conversation history
• Removes all message history in current conversation
• Useful when changing topics or when context becomes too long

**💾 Memory** - AI memory management
• AI remembers your preferences, settings, and personal information
• Access via Options → Capabilities → Memory to view or delete stored information
• AI automatically saves relevant details during conversations

**🤖 Model** - AI model selection
• GPT-4.1-mini: Fast and economical model
• GPT-4.1: More powerful model with better response quality
• Claude models: Anthropic models with good context understanding
• Ollama models: Local open-source models

**👥 Role** - Bot roles
• Assistant: Regular helper
• Funnyman: Responds with humor
• IT: Technical specialist
• Chef: Cooking expert
• Greek: Greek language translator
• English Translator: English translator and corrector
• And other specialized roles...
• ➕ New role: your own role with its prompt, model, One Off and thinking, and for calls the notes about the end of your phrases and the longest pause, ✏️ Edit my roles: change, delete or export it to a file, 📥 Import a role: from such a file

---

📚 **AI Usage Examples**

**1. General conversation:**
"Explain how blockchain works in simple terms"

**2. Programming:**
"Write a Python function to sort a list in descending order"

**3. Code analysis:**
"Find errors in this code: [paste code]"

**4. Creative tasks:**
"Come up with a name for a food delivery startup"

**5. Working with images:**
Send a photo and ask: "What's shown in this picture?"

**6. Documents:**
Send a PDF, Word, Excel or text file with a question, or reply to a file with a question
PDF is read only by models with 📄

**7. Image generation:**
"Generate an image: sunset over ocean in impressionist style"
"Write a short article about Cyprus with two illustrations" — pictures are placed inside the text
"Recommend five detective movies with posters"

**8. Data analysis:**
"Analyze this sales data and give recommendations"

**9. Translations:**
Use "English Translator" or "Greek" role for quality translations

**10. Learning:**
"Explain quantum physics using Schrödinger's cat example"

**11. Voice messages:**
Send a voice message - bot will recognize speech and respond
Models with 👂 hear your voice messages and audio files themselves, without recognition
Press **📞 Live call** in the options to talk to a model like on the phone, if it is allowed to you. "Model of the chat" there is your current model, it is slower. During the call you can minimize the page, write and send photos in the chat. The length of a call is limited
Send an audio file and ask for its text, or ask to read a text aloud

**12. Web app creation:**
"Create a web app — a calculator with dark theme"
"Make a todo list app and add sharing"
Bot will generate a full single-page app and open it right in Telegram

**13. Interests:**
"What unfinished games do I have?", "Add Dune to the books I will read", "Remind me about the dentist on Friday at 10"
Set your token in the options → 🛠 Capabilities → 📚 Interests, if the bot is connected to this app

---

🌐 **Web Apps**

The bot can create fully functional web applications accessible directly in Telegram:
• Just describe what you want — the bot generates a complete HTML/JS/CSS app
• Apps are hosted automatically and open as Telegram Mini Apps
• You can request edits: "add a dark theme", "add export to CSV"
• Apps support AI features (LLM, image generation) via built-in APIs
• Share your app with other users via a link
• Manage your apps via **📱 My Web Apps** in the main menu

Examples of apps you can create:
– Calculators, converters, timers
– Note-taking, todo lists, habit trackers
– Mini games (quiz, memory, snake)
– Data visualisation (charts, tables)
– AI-powered tools (text summariser, translator, image generator)

---

💡 **Useful Tips:**

• Use "One Off" mode for independent questions
• Clear history when changing discussion topics  
• Choose appropriate role for specific tasks
• Experiment with different models for better results
• Use images for visual analysis
• Voice messages are convenient for quick text input
"""