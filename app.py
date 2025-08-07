from flask import Flask, render_template, request, jsonify, session
from chat_logic import get_bot_response

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Required for session

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_input = request.json['message']
    return jsonify({'response': get_bot_response(user_input)})  # ✅ Only pass 1 arg

    # Initialize session memory if it doesn't exist
    if 'memory' not in session:
        session['memory'] = {}

    # Convert ImmutableDict to regular dict
    memory = dict(session['memory'])

    # Get bot response using logic from Chat_Logic_Rewrite.py
    bot_reply = get_bot_response(user_message, memory)

    # Update session memory
    session['memory'] = memory

    return jsonify({'response': bot_reply})

if __name__ == '__main__':
    app.run(debug=True)

