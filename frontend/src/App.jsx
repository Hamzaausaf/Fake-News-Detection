import React, { useState } from 'react'
import styles from './App.module.css'
import { predictText, predictImage, predictMultimodal } from './api'
import ResultCard from './ResultCard'

const TABS = [
  { id: 'text', label: 'Text Input', icon: '📝' },
  { id: 'image', label: 'Image Upload', icon: '🖼️' },
  { id: 'multimodal', label: 'Text + Image', icon: '🔀' },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('text')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const [textInput, setTextInput] = useState('')
  const [imageInput, setImageInput] = useState(null)
  const [multimodalText, setMultimodalText] = useState('')
  const [multimodalImage, setMultimodalImage] = useState(null)
  const [imagePreviewUrl, setImagePreviewUrl] = useState(null)

  const resetResult = () => {
    setResult(null)
    setError(null)
  }

  const handleSubmitText = async (e) => {
    e.preventDefault()
    resetResult()
    if (!textInput.trim()) {
      setError('Please enter some text.')
      return
    }
    setLoading(true)
    try {
      const data = await predictText(textInput)
      setResult(data)
    } catch (err) {
      setError(err.message || 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  const handleSubmitImage = async (e) => {
    e.preventDefault()
    resetResult()
    if (!imageInput) {
      setError('Please select an image.')
      return
    }
    setLoading(true)
    if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl)
    setImagePreviewUrl(URL.createObjectURL(imageInput))
    try {
      const data = await predictImage(imageInput)
      setResult(data)
    } catch (err) {
      setError(err.message || 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  const handleSubmitMultimodal = async (e) => {
    e.preventDefault()
    resetResult()
    if (!multimodalText.trim() && !multimodalImage) {
      setError('Enter text and/or upload an image.')
      return
    }
    setLoading(true)
    try {
      const data = await predictMultimodal({ text: multimodalText || undefined, image: multimodalImage || undefined })
      setResult(data)
    } catch (err) {
      setError(err.message || 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className={styles.wrapper}>
      <header className={styles.header}>
        <h1 className={styles.title}>Fake News Detection System</h1>
        <p className={styles.subtitle}>Text · Image · Text + Image</p>
      </header>

      <div className={styles.tabs}>
        {TABS.map((tab) => (
          <button
            key={tab.id}
            className={activeTab === tab.id ? styles.tabActive : styles.tab}
            onClick={() => { setActiveTab(tab.id); resetResult(); }}
          >
            <span className={styles.tabIcon}>{tab.icon}</span>
            {tab.label}
          </button>
        ))}
      </div>

      <main className={styles.main}>
        <div className={styles.panel}>
          <form
            onSubmit={
              activeTab === 'text' ? handleSubmitText :
              activeTab === 'image' ? handleSubmitImage :
              handleSubmitMultimodal
            }
            className={styles.form}
          >
            {activeTab === 'text' && (
              <>
                <label className={styles.label}>Paste or type news text</label>
                <textarea
                  className={styles.textarea}
                  value={textInput}
                  onChange={(e) => setTextInput(e.target.value)}
                  placeholder="Enter news article or claim..."
                  rows={6}
                />
              </>
            )}

            {activeTab === 'image' && (
              <>
                <label className={styles.label}>Upload news image or screenshot</label>
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  className={styles.fileInput}
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    setImageInput(f || null)
                  }}
                />
              </>
            )}

            {activeTab === 'multimodal' && (
              <>
                <label className={styles.label}>Text (optional)</label>
                <textarea
                  className={styles.textarea}
                  value={multimodalText}
                  onChange={(e) => setMultimodalText(e.target.value)}
                  placeholder="Paste text..."
                  rows={3}
                />
                <label className={styles.label}>Image (optional)</label>
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  className={styles.fileInput}
                  onChange={(e) => setMultimodalImage(e.target.files?.[0] || null)}
                />
              </>
            )}

            <button type="submit" className={styles.submitBtn} disabled={loading}>
              {loading ? 'Analyzing…' : 'Detect'}
            </button>
          </form>
        </div>

        <div className={styles.resultPanel}>
          {error && (
            <div className={styles.error}>
              {error}
            </div>
          )}
          {result && (
            <>
              <ResultCard result={result} />
              {activeTab === 'image' && imagePreviewUrl && (
                <div className={styles.imagePreview}>
                  <h3>Image preview</h3>
                  <img src={imagePreviewUrl} alt="Uploaded" />
                </div>
              )}
              {result.fusion && (result.fusion.text_only || result.fusion.image_only || (result.fusion.text_label && result.fusion.image_label)) && (
                <div className={styles.fusionInfo}>
                  <h3>Fusion</h3>
                  {result.fusion.text_label != null && (
                    <p>Text: <strong>{result.fusion.text_label}</strong> ({result.fusion.text_confidence}%)</p>
                  )}
                  {result.fusion.image_label != null && (
                    <p>Image: <strong>{result.fusion.image_label}</strong> ({result.fusion.image_confidence}%)</p>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </main>
    </div>
  )
}
