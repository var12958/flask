from flask import Flask, render_template, jsonify
from knn import load_and_train, run_prediction
import traceback

app = Flask(__name__)

# ── Load model at startup ──────────────────────────────────────────────────
try:
    load_and_train()
    model_ready = True
except Exception as e:
    model_ready = False
    model_error = str(e)


@app.route('/')
def index():
    """Display the main dashboard"""
    return render_template('index.html', model_ready=model_ready)


@app.route('/api/predict', methods=['GET'])
def predict():
    """API endpoint for getting BTC predictions"""
    try:
        if not model_ready:
            return jsonify({'error': f'Model not ready: {model_error}'}), 500
        
        result = run_prediction()
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """Check model status"""
    return jsonify({
        'ready': model_ready,
        'error': model_error if not model_ready else None
    })


if __name__ == '__main__':
    print("🚀 Starting BTC Prediction Flask Server...")
    print("📊 Open your browser and go to: http://localhost:5000")
    app.run(debug=True, host='localhost', port=5000)
