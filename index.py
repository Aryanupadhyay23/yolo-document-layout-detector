from flask import Flask, request, jsonify, send_file, make_response, render_template
from flask_cors import CORS
import io
import json
from inference import predict

# Create Flask app

app = Flask(__name__)
CORS(app)


# Home Route (UI)

@app.route('/')
def home():
    return render_template('index.html')


# Prediction Route

@app.route('/predict', methods=['POST'])
def upload_image():

    # Check if image is provided
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    image = request.files['image']

    if image.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        # Run inference
        annotated_image, detection_results = predict(image)

        # Convert bytes to buffer
        image_buffer = io.BytesIO(annotated_image)

        # Create response
        response = make_response(
            send_file(
                image_buffer,
                mimetype='image/jpeg',
                as_attachment=False
            )
        )

        # Attach detection results in header
        response.headers['Detection-Results'] = json.dumps(detection_results)

        return response

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Run App

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)