import React from 'react'
import styles from './ResultCard.module.css'

export default function ResultCard({ result }) {
  if (!result) return null
  const isReal = result.label === 'Real'
  const confidence = result.confidence ?? 0
  const topWords = result.top_words || []

  return (
    <div className={styles.card}>
      <div className={styles.badgeRow}>
        <span className={isReal ? styles.badgeReal : styles.badgeFake}>
          {result.label}
        </span>
        <span className={styles.confidence}>
          {confidence}% confidence
        </span>
      </div>
      {result.error && (
        <p className={styles.errorText}>{result.error}</p>
      )}
      {result.hint && (
        <p className={styles.hint}>{result.hint}</p>
      )}
      {topWords.length > 0 && (
        <div className={styles.topWords}>
          <h4>Important words</h4>
          <div className={styles.tags}>
            {topWords.map((w, i) => (
              <span key={i} className={styles.tag}>{w}</span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
