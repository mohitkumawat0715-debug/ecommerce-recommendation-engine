import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  fetchCrossSell,
  fetchHealth,
  fetchRecommendations,
  fetchSimilarItems,
  fetchUserProfile,
} from './api';
import ItemCard from './components/ItemCard';
import './App.css';

const PRESET_USERS = [
  { id: 'user_231', label: 'user_231 (Home lover)' },
  { id: 'user_143', label: 'user_143 (Electronics lover)' },
  { id: 'user_017', label: 'user_017 (Fashion lover)' },
  { id: 'user_327', label: 'user_327 (Beauty lover)' },
  { id: 'user_new_visitor', label: 'Cold user (new visitor)' },
];

const CATEGORIES = ['All', 'Electronics', 'Fashion', 'Home', 'Beauty', 'Sports', 'Books'];

function formatInr(val) {
  const num = Number(val || 0);
  return `Rs ${Math.round(num).toLocaleString('en-IN')}`;
}

export default function App() {
  const [health, setHealth] = useState({ status: 'checking' });
  const [selectedPreset, setSelectedPreset] = useState('user_231');
  const [customUserId, setCustomUserId] = useState('user_231');
  const [explore, setExplore] = useState(0.1);
  const [category, setCategory] = useState('All');

  const [recs, setRecs] = useState([]);
  const [recMeta, setRecMeta] = useState(null);
  const [profile, setProfile] = useState(null);
  const [loadingRecs, setLoadingRecs] = useState(false);
  const [apiError, setApiError] = useState('');

  // PDP Similar panel state
  const [similarSeed, setSimilarSeed] = useState(null);
  const [similarItems, setSimilarItems] = useState([]);
  const [loadingSimilar, setLoadingSimilar] = useState(false);

  // Cart & Cross-sell state
  const [cart, setCart] = useState([]);
  const [crossSellItems, setCrossSellItems] = useState([]);
  const [loadingCrossSell, setLoadingCrossSell] = useState(false);

  const checkHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch {
      setHealth({ status: 'down' });
    }
  }, []);

  const loadRecommendations = useCallback(async (userIdToLoad, exploreVal, categoryVal) => {
    const cleanUser = (userIdToLoad || '').trim();
    if (!cleanUser) return;

    setLoadingRecs(true);
    setApiError('');

    try {
      const [recData, profileData] = await Promise.all([
        fetchRecommendations({
          userId: cleanUser,
          k: 20,
          explore: exploreVal,
          seed: 42,
          category: categoryVal,
        }),
        fetchUserProfile(cleanUser),
      ]);
      setRecs(recData.items || []);
      setRecMeta({
        user_id: recData.user_id,
        cold_start: recData.cold_start,
        k: recData.k,
        latency_ms: recData.latency_ms,
        candidate_count: recData.candidate_count,
      });
      setProfile(profileData);
      setHealth((prev) => (prev.status === 'down' ? { ...prev, status: 'ok' } : prev));
    } catch {
      setRecs([]);
      setRecMeta(null);
      setProfile(null);
      setHealth({ status: 'down' });
      setApiError(
        'API not reachable. Start backend: uvicorn src.api.app:app --host 127.0.0.1 --port 8000'
      );
    } finally {
      setLoadingRecs(false);
    }
  }, []);

  // Auto-fetch health + user_231 on first load
  useEffect(() => {
    checkHealth();
    loadRecommendations('user_231', 0.1, 'All');
  }, [checkHealth, loadRecommendations]);

  // Fetch cart cross-sell whenever cart items change
  useEffect(() => {
    if (cart.length === 0) {
      setCrossSellItems([]);
      return;
    }
    let cancelled = false;
    setLoadingCrossSell(true);
    fetchCrossSell(
      cart.map((c) => c.item_id),
      8
    )
      .then((data) => {
        if (!cancelled) setCrossSellItems(data.items || []);
      })
      .catch(() => {
        if (!cancelled) setCrossSellItems([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingCrossSell(false);
      });
    return () => {
      cancelled = true;
    };
  }, [cart]);

  const handlePresetChange = (e) => {
    const val = e.target.value;
    setSelectedPreset(val);
    setCustomUserId(val);
    loadRecommendations(val, explore, category);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    loadRecommendations(customUserId, explore, category);
  };

  const handleSimilarClick = async (item) => {
    setSimilarSeed(item);
    setLoadingSimilar(true);
    try {
      const data = await fetchSimilarItems(item.item_id, 8);
      setSimilarItems(data.items || []);
    } catch {
      setSimilarItems([]);
    } finally {
      setLoadingSimilar(false);
    }
  };

  const handleAddToCart = (item) => {
    setCart((prev) => {
      if (prev.some((c) => c.item_id === item.item_id)) return prev;
      return [...prev, { item_id: item.item_id, title: item.title, price: item.price }];
    });
  };

  const handleRemoveFromCart = (itemId) => {
    setCart((prev) => prev.filter((c) => c.item_id !== itemId));
  };

  const cartIdSet = useMemo(() => new Set(cart.map((c) => c.item_id)), [cart]);

  const maxRecScore = useMemo(
    () => recs.reduce((acc, it) => Math.max(acc, Number(it.score || 0)), 0),
    [recs]
  );
  const maxSimScore = useMemo(
    () => similarItems.reduce((acc, it) => Math.max(acc, Number(it.score || 0)), 0),
    [similarItems]
  );
  const maxCrossScore = useMemo(
    () => crossSellItems.reduce((acc, it) => Math.max(acc, Number(it.score || 0)), 0),
    [crossSellItems]
  );

  const isHealthy = health.status === 'ok';

  return (
    <div className="app-shell">
      <header className="header">
        <div className="header-main">
          <div>
            <h1>E-Commerce Recommendation Engine</h1>
            <p className="subtitle">FAISS candidates + LightGBM LambdaMART ranking</p>
          </div>
          <div className="health-pill" title={isHealthy ? 'Backend healthy' : 'Backend unreachable'}>
            <span className={`health-dot ${isHealthy ? 'health-dot--ok' : 'health-dot--down'}`} />
            <span>{isHealthy ? 'API Online' : 'API Offline'}</span>
          </div>
        </div>

        <div className="stats-bar">
          <span>Test NDCG@10 0.148</span>
          <span className="stats-sep">|</span>
          <span>Candidate Recall@100 60.8%</span>
          <span className="stats-sep">|</span>
          <span>API p95 128ms</span>
          <span className="stats-sep">|</span>
          <span>37 tests passing</span>
        </div>
      </header>

      <main className="main-content">
        <form className="controls-bar" onSubmit={handleSubmit}>
          <div className="control-group">
            <label htmlFor="preset-user">Preset User</label>
            <select id="preset-user" value={selectedPreset} onChange={handlePresetChange}>
              {PRESET_USERS.map((u) => (
                <option key={u.id} value={u.id}>
                  {u.label}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label htmlFor="custom-user">Custom User ID</label>
            <input
              id="custom-user"
              type="text"
              value={customUserId}
              onChange={(e) => setCustomUserId(e.target.value)}
              placeholder="e.g. user_231"
            />
          </div>

          <div className="control-group control-group--slider">
            <label htmlFor="explore-slider">Explore {Math.round(explore * 100)}%</label>
            <input
              id="explore-slider"
              type="range"
              min="0"
              max="0.3"
              step="0.05"
              value={explore}
              onChange={(e) => setExplore(parseFloat(e.target.value))}
            />
          </div>

          <div className="control-group">
            <label htmlFor="category-filter">Category</label>
            <select
              id="category-filter"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            >
              {CATEGORIES.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>
          </div>

          <button type="submit" className="btn btn-primary btn-fetch" disabled={loadingRecs}>
            {loadingRecs ? 'Loading...' : 'Get Recommendations'}
          </button>
        </form>

        {apiError && (
          <div className="alert-error" role="alert">
            {apiError}
          </div>
        )}

        {/* User Profile Strip */}
        {profile && (
          <section className="profile-strip" aria-label="User Profile">
            {profile.cold_start ? (
              <div className="profile-cold">
                <span className="cold-badge">cold_start</span>
                <span>New visitor - showing popular items</span>
              </div>
            ) : (
              <div className="profile-metrics">
                <div>
                  <span className="profile-label">Top Category</span>
                  <strong>{profile.u_top_category}</strong>
                </div>
                <div>
                  <span className="profile-label">Top Brand</span>
                  <strong>{profile.u_top_brand}</strong>
                </div>
                <div>
                  <span className="profile-label">Purchases</span>
                  <strong>{profile.u_purchases}</strong>
                </div>
                <div>
                  <span className="profile-label">AOV</span>
                  <strong>{formatInr(profile.u_aov)}</strong>
                </div>
                <div>
                  <span className="profile-label">Recency</span>
                  <strong>{profile.u_recency_days} days</strong>
                </div>
              </div>
            )}

            {recMeta && (
              <div className="latency-meta">
                {recMeta.cold_start && <span className="cold-badge">Cold Start</span>}
                <span>
                  {recMeta.k} items from {recMeta.candidate_count} candidates in{' '}
                  {Math.round(recMeta.latency_ms)}ms
                </span>
              </div>
            )}
          </section>
        )}

        {/* Cart Strip */}
        {cart.length > 0 && (
          <section className="cart-strip" aria-label="Shopping Cart">
            <div className="cart-strip-header">
              <strong>Cart ({cart.length})</strong>
              <button
                type="button"
                className="btn-link"
                onClick={() => setCart([])}
              >
                Clear Cart
              </button>
            </div>
            <div className="cart-chips">
              {cart.map((c) => (
                <span key={c.item_id} className="cart-chip">
                  <span>{c.title}</span>
                  <button
                    type="button"
                    className="chip-remove"
                    onClick={() => handleRemoveFromCart(c.item_id)}
                    aria-label={`Remove ${c.title}`}
                  >
                    x
                  </button>
                </span>
              ))}
            </div>
          </section>
        )}

        {/* Cart Cross-Sell Panel */}
        {cart.length > 0 && (
          <section className="panel" aria-label="Frequently bought together">
            <div className="panel-header">
              <h2>Frequently bought together</h2>
              <span className="panel-sub">Co-occurrence cross-sell excluding cart items</span>
            </div>
            {loadingCrossSell ? (
              <p className="status-text">Loading cross-sell items...</p>
            ) : crossSellItems.length === 0 ? (
              <p className="status-text">No cross-sell suggestions available.</p>
            ) : (
              <div className="rec-grid rec-grid--compact">
                {crossSellItems.map((item) => (
                  <ItemCard
                    key={item.item_id}
                    item={item}
                    maxScore={maxCrossScore}
                    compact
                    inCart={cartIdSet.has(item.item_id)}
                    onSimilar={handleSimilarClick}
                    onAddToCart={handleAddToCart}
                  />
                ))}
              </div>
            )}
          </section>
        )}

        {/* Home Feed Recommendation Grid */}
        <section className="panel" aria-label="Recommended for you">
          <div className="panel-header">
            <h2>Recommended for {recMeta ? recMeta.user_id : customUserId}</h2>
            <span className="panel-sub">LightGBM LambdaMART + diversity caps + epsilon-greedy</span>
          </div>

          {loadingRecs ? (
            <p className="status-text">Loading recommendations...</p>
          ) : !apiError && recs.length === 0 ? (
            <p className="status-text">No recommendations for this filter</p>
          ) : (
            <div className="rec-grid">
              {recs.map((item) => (
                <ItemCard
                  key={item.item_id}
                  item={item}
                  maxScore={maxRecScore}
                  inCart={cartIdSet.has(item.item_id)}
                  onSimilar={handleSimilarClick}
                  onAddToCart={handleAddToCart}
                />
              ))}
            </div>
          )}
        </section>

        {/* PDP Similar Items Panel */}
        {similarSeed && (
          <section className="panel panel--similar" aria-label="Similar items">
            <div className="panel-header">
              <div>
                <h2>Similar to {similarSeed.title}</h2>
                <span className="panel-sub">
                  PDP retrieval: FAISS TF-IDF ANN + item-item co-occurrence (seed excluded)
                </span>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setSimilarSeed(null);
                  setSimilarItems([]);
                }}
              >
                Close
              </button>
            </div>
            {loadingSimilar ? (
              <p className="status-text">Loading similar items...</p>
            ) : similarItems.length === 0 ? (
              <p className="status-text">No similar items found.</p>
            ) : (
              <div className="rec-grid rec-grid--compact">
                {similarItems.map((item) => (
                  <ItemCard
                    key={item.item_id}
                    item={item}
                    maxScore={maxSimScore}
                    compact
                    inCart={cartIdSet.has(item.item_id)}
                    onSimilar={handleSimilarClick}
                    onAddToCart={handleAddToCart}
                  />
                ))}
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
