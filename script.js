// Persist the visitor's theme choice and follow the system until they choose.
const themeButton = document.querySelector('.theme-toggle');
const systemTheme = window.matchMedia('(prefers-color-scheme: dark)');
let explicitTheme = null;
try { explicitTheme = localStorage.getItem('homepage-theme'); } catch (_) {}
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#111a28' : '#f7f9fd';
  if (themeButton) {
    const label = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
    themeButton.setAttribute('aria-label', label);
    themeButton.title = label;
  }
}
applyTheme(document.documentElement.dataset.theme || 'light');
if (themeButton) {
  themeButton.hidden = false;
  themeButton.addEventListener('click', () => {
    explicitTheme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(explicitTheme);
    try { localStorage.setItem('homepage-theme', explicitTheme); } catch (_) {}
  });
}
systemTheme.addEventListener('change', event => {
  if (explicitTheme !== 'dark' && explicitTheme !== 'light') applyTheme(event.matches ? 'dark' : 'light');
});

// Navigation is enhanced only when the browser supports IntersectionObserver.
const links = [...document.querySelectorAll('nav a[href^="#"]')];
const sections = [...document.querySelectorAll('main > section[id]')];
if ('IntersectionObserver' in window) {
  const visibility = new Map();
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => visibility.set(entry.target.id, entry.isIntersecting));
    const current = sections.find(section => visibility.get(section.id));
    links.forEach(link => {
      if (current && link.hash === `#${current.id}`) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }, {rootMargin: '-10% 0px -40% 0px', threshold: 0});
  sections.forEach(section => observer.observe(section));
}

// Native links still open the original images when JavaScript is unavailable.
const viewer = document.querySelector('.image-viewer');
if (viewer && typeof viewer.showModal === 'function') {
  document.querySelectorAll('a.image-link').forEach(link => {
    link.addEventListener('click', event => {
      if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const image = new Image();
      image.src = link.href;
      image.alt = link.querySelector('img').alt;
      viewer.querySelector('.viewer-content').replaceChildren(image);
      viewer.querySelector('#image-viewer-title').textContent = link.dataset.caption;
      viewer.querySelector('.viewer-original').href = link.href;
      viewer.showModal();
      document.body.classList.add('image-open');
    });
  });
  viewer.querySelector('.viewer-close').addEventListener('click', () => viewer.close());
  viewer.addEventListener('close', () => document.body.classList.remove('image-open'));
  viewer.addEventListener('click', event => {
    const bounds = viewer.getBoundingClientRect();
    if (event.target === viewer && (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom)) viewer.close();
  });
}
