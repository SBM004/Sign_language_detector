import { useState, useRef, useEffect } from 'react'
import './App.css'

function App() {
  const [prediction, setPrediction] = useState('')
  const [isDetecting, setIsDetecting] = useState(false)
  const [modelStatus, setModelStatus] = useState('checking')
  const [error, setError] = useState('')
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const intervalRef = useRef(null)

  // Check API health and model status
  useEffect(() => {
    fetch('http://localhost:5000/health')
      .then(res => res.json())
      .then(data => {
        setModelStatus(data.model_loaded ? 'ready' : 'not_trained')
      })
      .catch(err => {
        setModelStatus('error')
        setError('Backend not running. Please start the Flask server.')
      })
  }, [])

  // Start webcam
  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { width: 640, height: 480 } 
      })
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
      setError('')
    } catch (err) {
      setError('Failed to access webcam: ' + err.message)
    }
  }

  // Stop webcam
  const stopWebcam = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks()
      tracks.forEach(track => track.stop())
      videoRef.current.srcObject = null
    }
  }

  // Capture and send frame to backend
  const captureAndDetect = async () => {
    if (!videoRef.current || !canvasRef.current) return

    const video = videoRef.current
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')

    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    ctx.drawImage(video, 0, 0)

    // Convert canvas to base64
    const imageData = canvas.toDataURL('image/jpeg', 0.8)

    try {
      const response = await fetch('http://localhost:5000/detect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: imageData })
      })

      const data = await response.json()
      
      if (data.error) {
        setError(data.error)
        if (data.message) setError(data.message)
      } else {
        setPrediction(data.prediction || 'No sign detected')
        setError('')
      }
    } catch (err) {
      setError('Detection failed: ' + err.message)
    }
  }

  // Start/stop detection
  const toggleDetection = () => {
    if (isDetecting) {
      // Stop detection
      if (intervalRef.current) {
        clearInterval(intervalRef.current)
        intervalRef.current = null
      }
      stopWebcam()
      setIsDetecting(false)
      setPrediction('')
    } else {
      // Start detection
      startWebcam()
      setIsDetecting(true)
      
      // Detect every 500ms
      intervalRef.current = setInterval(() => {
        captureAndDetect()
      }, 500)
    }
  }

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopWebcam()
      if (intervalRef.current) {
        clearInterval(intervalRef.current)
      }
    }
  }, [])

  return (
    <div className="app">
      <h1>🤟 Sign Language Detector</h1>
      
      <div className="status">
        <p>Model Status: 
          <span className={`status-${modelStatus}`}>
            {modelStatus === 'ready' && ' ✓ Ready'}
            {modelStatus === 'not_trained' && ' ⚠ Not Trained'}
            {modelStatus === 'checking' && ' ⏳ Checking...'}
            {modelStatus === 'error' && ' ✗ Error'}
          </span>
        </p>
      </div>

      {error && (
        <div className="error">
          <p>⚠️ {error}</p>
          {error.includes('Backend not running') && (
            <p style={{ fontSize: '0.9em', marginTop: '10px' }}>
              Run: <code>python app.py</code>
            </p>
          )}
          {error.includes('Model not trained') && (
            <p style={{ fontSize: '0.9em', marginTop: '10px' }}>
              Run: <code>python main.py</code> and choose option 1 to train
            </p>
          )}
        </div>
      )}

      <div className="video-container">
        <video 
          ref={videoRef} 
          autoPlay 
          playsInline
          style={{ display: isDetecting ? 'block' : 'none' }}
        />
        {!isDetecting && (
          <div className="placeholder">
            <p>Click "Start Detection" to begin</p>
          </div>
        )}
        <canvas ref={canvasRef} style={{ display: 'none' }} />
      </div>

      {prediction && (
        <div className="prediction">
          <h2>Detected Sign:</h2>
          <p className="prediction-text">{prediction}</p>
        </div>
      )}

      <button 
        onClick={toggleDetection}
        className={isDetecting ? 'stop-btn' : 'start-btn'}
        disabled={modelStatus !== 'ready'}
      >
        {isDetecting ? '⏸ Stop Detection' : '▶ Start Detection'}
      </button>

      {modelStatus === 'not_trained' && (
        <p className="hint">
          Please train the model first by running: <code>python main.py</code>
        </p>
      )}
    </div>
  )
}

export default App
