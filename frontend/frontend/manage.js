/* Reads reviews, review aggregate analysis and complaint totals from FastAPI. */
const API_BASE_URL = 'http://127.0.0.1:8000'; // Change if the backend runs elsewhere.
let reviewFilter = 'all';
let reviewAggregate = null;
let reviewRecords = null;
let reviewRecordsError = false;
let complaintAggregate = null;
let complaintError = false;
let complaintLoaded = false;

const escapeHtml = value => String(value ?? '—').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
const categoryNames = {
  food: 'Food', service: 'Service', price: 'Price', ambience: 'Ambience',
  'anecdotes/miscellaneous': 'Other'
};
const complaintCategoryNames = {
  cancellation: 'Cancellation',
  cold_food: 'Cold food',
  courier_problem: 'Courier problem',
  late_delivery: 'Late delivery',
  missing_item: 'Missing item',
  payment_issue: 'Payment issue',
  refund_request: 'Refund request',
  wrong_order: 'Wrong order'
};
const complaintCategoryOrder = [
  'cancellation', 'cold_food', 'courier_problem', 'late_delivery',
  'missing_item', 'payment_issue', 'refund_request', 'wrong_order'
];
const sentimentClass = value => ['positive', 'negative', 'neutral', 'conflict'].includes(String(value).toLowerCase()) ? String(value).toLowerCase() : 'neutral';

async function getJson(path) {
  const response = await fetch(`${API_BASE_URL.replace(/\/$/, '')}${path}`, { headers: { Accept: 'application/json' } });
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.json();
}

function renderOrders() {
  const tbody = document.getElementById('manageOrders');
  tbody.innerHTML = '<tr><td colspan="7" class="empty-state">Orders will appear here once the backend adds an endpoint to list them.</td></tr>';
  document.getElementById('statOrders').textContent = '—';
}

function formatPercent(value) {
  const number = Number(value);
  return Number.isFinite(number) && number >= 0 ? `${Math.round(number * 100)}%` : '—';
}

function formatDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'Date unavailable';
  return new Intl.DateTimeFormat('en', { dateStyle: 'medium', timeStyle: 'short' }).format(date);
}

function updateConnectionLabel() {
  const connected = Boolean(reviewAggregate) && Array.isArray(reviewRecords) && Boolean(complaintAggregate);
  document.getElementById('dataModeLabel').innerHTML = connected
    ? '<span></span> Reviews, complaints &amp; analysis connected'
    : '<span></span> Backend connection incomplete';
}

function renderComplaints() {
  const container = document.getElementById('complaintSummary');
  const stat = document.getElementById('statComplaints');
  if (!complaintLoaded || complaintError || !complaintAggregate) {
    stat.textContent = '—';
    if (complaintError) {
      container.innerHTML = '<div class="empty-state">Could not load the complaint summary. Make sure the backend is running at 127.0.0.1:8000.</div>';
    } else {
      container.innerHTML = '<div class="empty-state">Loading complaint categories…</div>';
    }
    return;
  }
  const total = Number(complaintAggregate.total_complaints) || 0;
  stat.textContent = total;
  const counts = new Map((Array.isArray(complaintAggregate.categories) ? complaintAggregate.categories : [])
    .map(item => [item.category, Number(item.count) || 0]));
  const ordered = complaintCategoryOrder.map(category => ({ category, count: counts.get(category) || 0 }));
  const max = Math.max(1, ...ordered.map(item => item.count));
  const active = ordered.filter(item => item.count > 0).length;
  const cards = ordered.map(item => {
    const width = item.count ? Math.max(4, Math.round((item.count / max) * 100)) : 0;
    return `<div class="complaint-cat"><div class="complaint-cat-head"><span>${escapeHtml(complaintCategoryNames[item.category] || item.category)}</span><strong>${item.count}</strong></div><div class="complaint-bar"><i style="width:${width}%"></i></div></div>`;
  }).join('');
  container.innerHTML = `<div class="aggregate-summary complaint-summary"><div><span>Total complaints</span><strong>${total}</strong></div><div><span>Categories with complaints</span><strong>${active} / ${ordered.length}</strong></div></div><div class="complaint-categories">${cards}</div>${total ? '' : '<p class="aggregate-muted complaint-empty">No complaints have been submitted yet — counts will fill in as customers report problems.</p>'}`;
}

function renderAggregate() {
  const list = document.getElementById('reviewsList');
  if (!reviewAggregate) {
    list.innerHTML = '<div class="empty-state">Could not load the review summary. Make sure the backend is running at 127.0.0.1:8000.</div>';
    document.getElementById('statReviews').textContent = reviewRecords?.length ?? '—';
    document.getElementById('statAverage').textContent = '—';
    return;
  }
  const aggregate = reviewAggregate;
  const sentiment = aggregate.sentiment || {};
  const confidence = sentiment.average_confidence;
  document.getElementById('statReviews').textContent = Number(aggregate.total_reviews) || 0;
  document.getElementById('statAverage').textContent = confidence == null ? '—' : formatPercent(confidence);
  if (!aggregate.total_reviews) {
    list.innerHTML = '<div class="empty-state">There are no saved reviews in the database yet.</div>';
    return;
  }
  const categories = Array.isArray(aggregate.categories) ? aggregate.categories : [];
  const visibleCategories = categories.filter(category => {
    if (reviewFilter === 'all') return Number(category.mentions) > 0;
    return Number(category[reviewFilter]) > 0;
  });
  const categoryCards = visibleCategories.map(category => {
    const name = categoryNames[category.category] || category.category;
    return `<article class="aggregate-card"><div class="aggregate-card-head"><strong>${escapeHtml(name)}</strong><span>${Number(category.mentions) || 0} mentions</span></div><div class="aggregate-counts"><span>Positive <b>${Number(category.positive) || 0}</b></span><span>Negative <b>${Number(category.negative) || 0}</b></span><span>Neutral <b>${Number(category.neutral) || 0}</b></span><span>Conflict <b>${Number(category.conflict) || 0}</b></span></div></article>`;
  }).join('');
  const terms = (Array.isArray(aggregate.terms) ? aggregate.terms : []).map(term => `<span class="aspect-tag">${escapeHtml(term.term)} · ${Number(term.mentions) || 0}</span>`).join('');
  list.innerHTML = `<div class="aggregate-summary"><div><span>Positive reviews</span><strong>${Number(sentiment.positive) || 0}</strong></div><div><span>Negative reviews</span><strong>${Number(sentiment.negative) || 0}</strong></div><div><span>Average model confidence</span><strong>${confidence == null ? '—' : formatPercent(confidence)}</strong></div></div><h3 class="aggregate-subtitle">Aspect breakdown</h3><div class="aggregate-categories">${categoryCards || '<div class="empty-state">No aspects match this filter.</div>'}</div><h3 class="aggregate-subtitle">Frequently mentioned terms</h3><div class="aggregate-terms">${terms || '<span class="aggregate-muted">No terms extracted.</span>'}</div>`;
}

function renderReviewRecords() {
  const container = document.getElementById('reviewRecords');
  if (reviewRecordsError) {
    container.innerHTML = '<div class="empty-state">Could not load individual reviews. Check the backend connection.</div>';
    return;
  }
  if (!Array.isArray(reviewRecords)) {
    container.innerHTML = '<div class="empty-state">Loading submitted reviews…</div>';
    return;
  }
  const visibleReviews = reviewRecords.filter(review => {
    if (reviewFilter === 'all') return true;
    return sentimentClass(review.sentiment?.sentiment) === reviewFilter;
  });
  if (!visibleReviews.length) {
    const message = reviewRecords.length ? 'No reviews match this sentiment filter.' : 'No customer reviews have been submitted yet.';
    container.innerHTML = `<div class="empty-state">${message}</div>`;
    return;
  }

  container.innerHTML = visibleReviews.map(review => {
    const rawSentiment = String(review.sentiment?.sentiment || 'Unknown').toLowerCase();
    const sentiment = sentimentClass(rawSentiment);
    const aspects = review.aspects || {};
    const categories = Array.isArray(aspects.categories) ? aspects.categories : [];
    const terms = Array.isArray(aspects.terms) ? aspects.terms : [];
    const categoryTags = categories.map(item => {
      const name = categoryNames[item.category] || item.category;
      const polarity = sentimentClass(item.sentiment);
      return `<span class="review-analysis-tag"><strong>${escapeHtml(name)}</strong><span class="mini-sentiment ${polarity}">${escapeHtml(item.sentiment)}</span><small>${formatPercent(item.confidence)} confidence</small></span>`;
    }).join('');
    const termTags = terms.map(item => {
      const polarity = sentimentClass(item.sentiment);
      return `<span class="review-analysis-tag"><strong>${escapeHtml(item.term)}</strong><span class="mini-sentiment ${polarity}">${escapeHtml(item.sentiment)}</span><small>${formatPercent(item.confidence)} confidence</small></span>`;
    }).join('');
    const reviewId = escapeHtml(review.id);
    const reviewDate = escapeHtml(formatDate(review.created_at));
    return `<article class="review-record-card"><div class="review-record-head"><div><strong>Review #${reviewId}</strong><time>${reviewDate}</time></div><span class="sentiment-pill ${sentiment}">${escapeHtml(rawSentiment)}</span></div><p class="review-record-text">${escapeHtml(review.text)}</p><p class="review-confidence">Overall sentiment confidence: <strong>${formatPercent(review.sentiment?.confidence)}</strong></p><div class="review-analysis-group"><h4>Aspect categories</h4><div class="review-analysis-tags">${categoryTags || '<span class="aggregate-muted">No categories detected.</span>'}</div></div><div class="review-analysis-group"><h4>Detected terms</h4><div class="review-analysis-tags">${termTags || '<span class="aggregate-muted">No terms extracted.</span>'}</div></div></article>`;
  }).join('');
}

async function loadReviewData() {
  const [aggregateResult, recordsResult] = await Promise.allSettled([
    getJson('/reviews/aggregate'),
    getJson('/reviews')
  ]);
  reviewAggregate = aggregateResult.status === 'fulfilled' ? aggregateResult.value : null;
  reviewRecords = recordsResult.status === 'fulfilled' && Array.isArray(recordsResult.value) ? recordsResult.value : null;
  reviewRecordsError = recordsResult.status === 'rejected';
  if (aggregateResult.status === 'rejected') console.warn('Could not load review aggregate.', aggregateResult.reason);
  if (recordsResult.status === 'rejected') console.warn('Could not load individual reviews.', recordsResult.reason);
  renderAggregate();
  renderReviewRecords();
  updateConnectionLabel();
}

async function loadComplaintData() {
  try {
    complaintAggregate = await getJson('/complaints/aggregate');
    complaintError = false;
  } catch (error) {
    complaintAggregate = null;
    complaintError = true;
    console.warn('Could not load complaint aggregate.', error.message);
  }
  complaintLoaded = true;
  renderComplaints();
  updateConnectionLabel();
}

document.querySelectorAll('[data-review-filter]').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('[data-review-filter]').forEach(tab => tab.classList.remove('active'));
  button.classList.add('active');
  reviewFilter = button.dataset.reviewFilter;
  renderAggregate();
  renderReviewRecords();
}));
renderOrders();
renderComplaints();
renderAggregate();
renderReviewRecords();
loadReviewData();
loadComplaintData();
