import argparse, pickle, json
from flask import Flask, request, jsonify

def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def create_app(model_path):
    app = Flask(__name__)
    model = load_model(model_path)

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status':'ok'})

    @app.route('/predict', methods=['POST'])
    def predict():
        body = request.get_json(force=True)
        feats = body.get('features')
        if feats is None:
            return jsonify({'error':'missing features'}), 400
        y = model.predict([feats])[0]
        return jsonify({'prediction': int(y)})
    return app

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--port', type=int, default=8000)
    args = ap.parse_args()
    app = create_app(args.model)
    app.run(host='0.0.0.0', port=args.port)
