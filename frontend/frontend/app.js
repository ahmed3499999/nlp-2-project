/* Local FastAPI backend. Change the URL if the server uses a different host or port. */
const API_BASE_URL = 'http://127.0.0.1:8000';
// The first review may load the BERT aspect model lazily (30–70s) and the first
// complaint loads BGE-small, so allow a generous timeout.
const API_TIMEOUT_MS = 120000;
let selectedRating = 0;
let chatState = null;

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
const aspectCategoryNames = {
  food: 'Food', service: 'Service', price: 'Price', ambience: 'Ambience',
  'anecdotes/miscellaneous': 'Other'
};

async function requestJson(path, body) {
  if (!API_BASE_URL) throw new Error('API endpoint is not configured');
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), API_TIMEOUT_MS);
  try {
    const response = await fetch(`${API_BASE_URL.replace(/\/$/, '')}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal
    });
    if (!response.ok) {
      let detail = '';
      try {
        const errorBody = await response.json();
        detail = typeof errorBody?.detail === 'string'
          ? errorBody.detail
          : (Array.isArray(errorBody?.detail) ? errorBody.detail.map(item => item.msg).join('; ') : '');
      } catch (_) { /* response body was not JSON */ }
      throw new Error(detail || `API returned ${response.status}`);
    }
    return await response.json();
  } finally {
    clearTimeout(timeout);
  }
}

function addMessage(content, sender = 'bot') {
  const messages = document.getElementById('chatMessages');
  const row = document.createElement('div');
  row.className = `message ${sender === 'user' ? 'user-message' : 'bot-message'}`;
  if (sender === 'bot') {
    const avatar = document.createElement('span');
    avatar.className = 'message-avatar';
    avatar.textContent = '🍃';
    row.appendChild(avatar);
  }
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = content;
  row.appendChild(bubble);
  const quickReplies = document.getElementById('quickReplies');
  messages.insertBefore(row, quickReplies || null);
  messages.scrollTop = messages.scrollHeight;
}

async function sendChatMessage(message) {
  const trimmed = message.trim();
  if (!trimmed) return;
  addMessage(trimmed, 'user');
  document.getElementById('chatInput').value = '';
  try {
    const result = await requestJson('/chatbot/message', { message: trimmed, state: chatState });
    chatState = result?.state || null;
    let reply = result?.reply || 'Your message was received.';
    if (result?.reference && !reply.includes(result.reference)) {
      reply += ` Reference: ${result.reference}`;
    }
    addMessage(reply);
  } catch (error) {
    console.warn('Chat API unavailable.', error.message);
    addMessage('The ordering assistant is currently unavailable. Please try again when the service is running.');
  }
}

function setupRating() {
  const buttons = [...document.querySelectorAll('.star-picker button')];
  buttons.forEach(button => {
    button.addEventListener('click', () => {
      selectedRating = Number(button.dataset.rating);
      buttons.forEach(star => {
        const active = Number(star.dataset.rating) <= selectedRating;
        star.classList.toggle('selected', active);
        star.setAttribute('aria-checked', String(Number(star.dataset.rating) === selectedRating));
      });
    });
  });
}

async function submitReview(event) {
  event.preventDefault();
  const review = document.getElementById('reviewText').value.trim();
  const message = document.getElementById('reviewMessage');
  message.classList.remove('error', 'success');
  if (!selectedRating) {
    message.textContent = 'Please choose a star rating first.';
    message.classList.add('error');
    return;
  }
  if (review.length < 5) {
    message.textContent = 'Please write at least 5 characters.';
    message.classList.add('error');
    return;
  }
  try {
    const result = await requestJson('/reviews', { text: review });
    const sentiment = result?.sentiment?.sentiment;
    const aspects = Array.isArray(result?.aspects?.categories)
      ? result.aspects.categories.map(item => `${aspectCategoryNames[item.category] || item.category} (${item.sentiment})`).join(', ')
      : '';
    let text = sentiment
      ? `Review #${result.id} submitted and analyzed: overall sentiment ${sentiment}.`
      : `Review #${result.id} submitted and analyzed.`;
    if (aspects) text += ` Aspects: ${aspects}.`;
    text += ' Note: the backend does not store the star rating yet.';
    message.textContent = text;
    message.classList.add('success');
    document.getElementById('reviewText').value = '';
    selectedRating = 0;
    document.querySelectorAll('.star-picker button').forEach(star => {
      star.classList.remove('selected');
      star.setAttribute('aria-checked', 'false');
    });
  } catch (error) {
    console.warn('Review API unavailable.', error.message);
    message.textContent = `Could not submit the review${error.message ? `: ${error.message}` : '. Please try again later.'}`;
    message.classList.add('error');
  }
}

async function submitComplaint(event) {
  event.preventDefault();
  const complaint = document.getElementById('complaintText').value.trim();
  const message = document.getElementById('complaintMessage');
  message.classList.remove('error', 'success');
  if (complaint.length < 5) {
    message.textContent = 'Please describe the problem in at least 5 characters.';
    message.classList.add('error');
    return;
  }
  const button = event.target.querySelector('button[type="submit"]');
  button.disabled = true;
  message.textContent = 'Classifying your complaint…';
  try {
    const result = await requestJson('/complaints', { text: complaint });
    const label = complaintCategoryNames[result?.category] || result?.category || 'Unknown';
    message.textContent = `Complaint #${result.id} recorded. Predicted category: ${label}.`;
    message.classList.add('success');
    document.getElementById('complaintText').value = '';
  } catch (error) {
    console.warn('Complaint API unavailable.', error.message);
    message.textContent = `Could not submit the complaint${error.message ? `: ${error.message}` : '. Please try again later.'}`;
    message.classList.add('error');
  } finally {
    button.disabled = false;
  }
}

document.getElementById('chatForm').addEventListener('submit', event => {
  event.preventDefault();
  sendChatMessage(document.getElementById('chatInput').value);
});
document.getElementById('quickReplies').addEventListener('click', event => {
  if (event.target.matches('button[data-message]')) sendChatMessage(event.target.dataset.message);
});
document.getElementById('reviewForm').addEventListener('submit', submitReview);
document.getElementById('complaintForm').addEventListener('submit', submitComplaint);
setupRating();
