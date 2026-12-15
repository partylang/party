"""A Flask app. Run it:  python app.py 8000"""
import sys

from flask import Flask, jsonify, request

from textstats import nearest, total_distance

app = Flask(__name__)

# a word list made the same way every time: no file to ship, nothing random
SYLLABLES = ["par", "ty", "mo", "de", "py", "thon", "arm", "as", "sem", "bly", "dis", "co", "race", "fast", "com", "pile"]
WORDS = [SYLLABLES[i % 16] + SYLLABLES[(i * 7 + 3) % 16] + SYLLABLES[(i * 11 + 5) % 16] for i in range(4000)]


@app.get("/")
def index():
    return jsonify(service="text", words=len(WORDS))


@app.get("/suggest")
def suggest():
    word = request.args.get("word", "partymode")
    at = nearest(WORDS, word)
    return jsonify(word=word, nearest=WORDS[at], total=total_distance(WORDS, word))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
