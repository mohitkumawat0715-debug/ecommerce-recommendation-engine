const REASON_LABELS = {
  similar_and_bought_together: 'Similar + bought together',
  similar_items: 'Similar to your taste',
  similar_content: 'Similar to your taste',
  frequently_bought_together: 'Bought together',
  users_also_interacted: 'Bought together',
  popular_in_category: 'Popular in category',
  popular_in_top_category: 'Popular in category',
  popular_cold_start: 'Popular right now',
  popular_global: 'Popular right now',
  exploration: 'Exploring for you',
};

const CATEGORY_STYLES = {
  Electronics: { bg: '#e8eef7', fg: '#1e3a5f', abbr: 'EL' },
  Fashion: { bg: '#f4edf5', fg: '#5b2c6f', abbr: 'FA' },
  Home: { bg: '#ebf3ee', fg: '#1e5631', abbr: 'HO' },
  Beauty: { bg: '#f9eef0', fg: '#7c2d3e', abbr: 'BE' },
  Sports: { bg: '#eef3f6', fg: '#1f4e5f', abbr: 'SP' },
  Books: { bg: '#f5f1e6', fg: '#6b4f1d', abbr: 'BK' },
};

function formatInr(price) {
  const rounded = Math.round(Number(price) || 0);
  return `Rs ${rounded.toLocaleString('en-IN')}`;
}

export default function ItemCard({
  item,
  maxScore,
  compact = false,
  inCart = false,
  onSimilar,
  onAddToCart,
}) {
  const catStyle = CATEGORY_STYLES[item.category] || {
    bg: '#eef0f3',
    fg: '#334155',
    abbr: (item.category || 'IT').slice(0, 2).toUpperCase(),
  };

  const scoreVal = Number(item.score ?? 0);
  const ratio =
    maxScore > 0 ? Math.max(8, Math.min(100, Math.round((Math.max(0, scoreVal) / maxScore) * 100))) : 0;
  const reasonLabel = REASON_LABELS[item.reason] || item.reason;
  const isExploration = item.reason === 'exploration';
  const sourcesText = Array.isArray(item.sources) ? item.sources.join(' / ') : '';

  return (
    <article className={`item-card ${compact ? 'item-card--compact' : ''}`}>
      <div className="card-top">
        <div
          className="cat-avatar"
          style={{ backgroundColor: catStyle.bg, color: catStyle.fg }}
          aria-hidden="true"
        >
          {catStyle.abbr}
        </div>
        <div className="card-top-meta">
          <span className="card-category">{item.category}</span>
          <span className="rank-badge">#{item.rank}</span>
        </div>
      </div>

      <h3 className="card-title" title={item.title}>
        {item.title}
      </h3>

      <div className="card-brand-price">
        <span className="card-brand">{item.brand}</span>
        <span className="card-price">{formatInr(item.price)}</span>
      </div>

      <div className="score-row">
        <div className="score-bar-track" aria-label={`Score ${scoreVal.toFixed(3)}`}>
          <div className="score-bar-fill" style={{ width: `${ratio}%` }} />
        </div>
        <span className="score-value">{scoreVal.toFixed(3)}</span>
      </div>

      <div className="reason-row">
        <span className={`reason-badge ${isExploration ? 'reason-badge--explore' : ''}`}>
          {reasonLabel}
        </span>
      </div>

      {sourcesText && <div className="card-sources">{sourcesText}</div>}

      <div className="card-actions">
        <button type="button" className="btn btn-secondary" onClick={() => onSimilar(item)}>
          Similar
        </button>
        <button
          type="button"
          className={`btn ${inCart ? 'btn-added' : 'btn-primary'}`}
          onClick={() => onAddToCart(item)}
        >
          {inCart ? 'In Cart' : 'Add to Cart'}
        </button>
      </div>
    </article>
  );
}
