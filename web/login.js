'use strict';

const form = document.querySelector('#login-form');
const profile = document.querySelector('#login-profile');
const password = document.querySelector('#login-password');
const button = form.querySelector('button');
const errorMessage = document.querySelector('#login-error');
const sessionChannel = new BroadcastChannel('folio-session');
sessionChannel.addEventListener('message', () => location.reload());
window.addEventListener('pageshow', event => {
  if (event.persisted) location.reload();
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (button.disabled) return;
  button.disabled = true;
  button.textContent = 'Signing in…';
  errorMessage.textContent = '';
  profile.removeAttribute('aria-invalid');
  try {
    const response = await fetch('/api/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile: profile.value, password: password.value }),
    });
    if (response.ok) {
      sessionChannel.postMessage('signed-in');
      location.replace(`/${location.hash}`);
      return;
    }
    const data = await response.json();
    errorMessage.textContent = data.error || 'Sign-in failed. Try again.';
    if (response.status === 401) {
      password.value = '';
      password.focus();
    } else if (response.status === 400) {
      profile.setAttribute('aria-invalid', 'true');
      profile.focus();
    }
  } catch {
    errorMessage.textContent = 'Unable to reach Folio. Try signing in again.';
  }
  button.disabled = false;
  button.textContent = 'Sign in';
});
