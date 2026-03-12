import gradio as gr
import google.generativeai as genai

# 1. Configure Gemini API
genai.configure(api_key="AIzaSyAtEp5DdwqjZ8F3VJxfo1n0QLe0xipRA2A")  # 🔑 Replace with your API key

# 2. Initialize Gemini 1.5 Flash
model = genai.GenerativeModel("gemini-1.5-flash")

# 3. Function to generate responses
def chat_with_gemini(user_input, history):
    if history is None:
        history = []
    
    # Build prompt with chat history
    prompt = ""
    for h in history:
        prompt += f"User: {h[0]}\nBot: {h[1]}\n"
    prompt += f"User: {user_input}\nBot:"
    
    # Call Gemini
    response = model.generate_content(prompt)
    bot_reply = response.text if response.text else "⚠️ No response received."
    
    # Update history
    history.append((user_input, bot_reply))
    return history, history

# 4. Gradio Chat Interface
with gr.Blocks() as demo:
    gr.Markdown("## 🤖 Chat with Gemini 1.5 Flash")
    
    chatbot = gr.Chatbot()
    msg = gr.Textbox(placeholder="Type your message here...")
    clear = gr.Button("Clear Chat")
    
    state = gr.State([])  # Store chat history
    
    msg.submit(chat_with_gemini, [msg, state], [chatbot, state])
    clear.click(lambda: ([], []), None, [chatbot, state])

# 5. Launch app
demo.launch()
