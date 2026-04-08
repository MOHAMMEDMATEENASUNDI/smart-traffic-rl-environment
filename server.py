from flask import Flask, send_from_directory

app = Flask(__name__)

# Serve the dashboard HTML
@app.route("/")
def index():
    return send_from_directory("demo", "traffic-rl.html")

# Serve static files (JS, CSS, etc.) if needed
@app.route("/demo/<path:path>")
def static_files(path):
    return send_from_directory("demo", path)

if __name__ == "__main__":
    app.run(debug=True)