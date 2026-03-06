import { useState } from 'react'
import './App.css'

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    setSelectedFile(e.target.files[0]);
    setPrediction(null);
    setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', selectedFile);

    try {
      const response = await fetch('http://localhost:3001/api/predict', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error('Failed to get prediction');
      }

      const data = await response.json();
      setPrediction(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>Tumor Detection System</h1>
        <p>Upload an image to detect if it contains a tumor</p>
      </header>
      <main className="App-main">
        <form onSubmit={handleSubmit} className="upload-form">
          <div className="file-input">
            <label htmlFor="image">Select Image:</label>
            <input
              type="file"
              id="image"
              accept="image/*"
              onChange={handleFileChange}
            />
          </div>
          <button type="submit" disabled={loading || !selectedFile}>
            {loading ? 'Processing...' : 'Predict'}
          </button>
        </form>

        {error && <div className="error">{error}</div>}

        {prediction && (
          <div className="prediction-result">
            <h2>Prediction Result</h2>
            <div className={`prediction-label ${prediction.prediction === 1 ? 'tumor' : 'no-tumor'}`}>
              {prediction.label}
            </div>
          </div>
        )}

        {selectedFile && (
          <div className="image-preview">
            <h3>Image Preview</h3>
            <img
              src={URL.createObjectURL(selectedFile)}
              alt="Preview"
              className="preview-image"
            />
          </div>
        )}
      </main>
      <footer className="App-footer">
        <p>© 2026 Tumor Detection System</p>
      </footer>
    </div>
  )
}

export default App
