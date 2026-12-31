const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

async function requestJson(path) {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && body.detail) detail = body.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json();
}

export function fetchHealth() {
  return requestJson('/health');
}

export function fetchRecommendations({ userId, k = 20, explore = 0.1, seed = 42, category = '' }) {
  const params = new URLSearchParams({
    user_id: userId,
    k: String(k),
    explore: String(explore),
    seed: String(seed),
  });
  if (category && category !== 'All') {
    params.set('category', category);
  }
  return requestJson(`/recommend?${params.toString()}`);
}

export function fetchUserProfile(userId) {
  return requestJson(`/users/${encodeURIComponent(userId)}/profile`);
}

export function fetchSimilarItems(itemId, k = 8) {
  return requestJson(`/similar/${encodeURIComponent(itemId)}?k=${k}`);
}

export function fetchCrossSell(itemIds, k = 8) {
  const joined = itemIds.map((id) => encodeURIComponent(id)).join(',');
  return requestJson(`/cross-sell?item_ids=${joined}&k=${k}`);
}
