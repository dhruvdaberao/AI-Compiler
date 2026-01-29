from flask import Flask, render_template, request, jsonify
import sys
import os

# Add parent directory to path to import compiler
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from compiler import pipeline

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    input_str = "1.0, 0.5, -0.2, 0.0" # Default sample
    
    if request.method == 'POST':
        try:
            input_str = request.form.get('input_vector', '')
            # Parse input
            vals = [float(x.strip()) for x in input_str.split(',')]
            
            # Run Pipeline
            result = pipeline.run_pipeline(vals)
            
        except Exception as e:
            result = pipeline.PipelineResult()
            result.log(f"Error parsing input: {e}")

    return render_template('index.html', result=result, input_str=input_str)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
