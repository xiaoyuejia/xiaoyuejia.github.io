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

// Load the 3D engine and model only when a visitor opens the preview.
const modelDialog = document.querySelector('.model-dialog');
const modelLinks = [...document.querySelectorAll('[data-model-preview]')];
if (modelDialog && modelLinks.length && typeof modelDialog.showModal === 'function') {
  let modelElement;
  let loading;
  let rotationEnabled = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let initialOrbit = '35deg 65deg 85%';
  let activeModelLink;
  let activeSource;
  const rotateButton = modelDialog.querySelector('.model-rotate');
  const resetButton = modelDialog.querySelector('.model-reset');
  const stage = modelDialog.querySelector('.model-stage');
  const status = modelDialog.querySelector('.model-status');
  function updateRotation() {
    if (modelElement) modelElement.autoRotate = rotationEnabled && modelDialog.open;
    rotateButton.setAttribute('aria-pressed', String(rotationEnabled));
    rotateButton.textContent = `Auto-rotate: ${rotationEnabled ? 'On' : 'Off'}`;
  }
  async function initializeModel() {
    await import('./assets/vendor/model-viewer-4.4.0.min.js');
    await customElements.whenDefined('model-viewer');
    modelElement = document.createElement('model-viewer');
    modelElement.id = 'robot-model';
    const attributes = {
      alt: 'Interactive robot CAD assembly',
      'camera-controls': '', 'touch-action': 'pan-y',
      'camera-orbit': initialOrbit, 'field-of-view': '30deg',
      'shadow-intensity': '0.7', exposure: '0.65', 'tone-mapping': 'neutral',
      'interaction-prompt': 'none', 'rotation-per-second': '16deg',
      'auto-rotate-delay': '800', loading: 'eager',
      'min-camera-orbit': 'auto 0deg auto', 'max-camera-orbit': 'auto 90deg auto'
    };
    Object.entries(attributes).forEach(([key, value]) => modelElement.setAttribute(key, value));
    // An invisible default pan marker can intercept a drag at the exact center.
    const panMarker = document.createElement('span');
    panMarker.slot = 'pan-target';
    panMarker.hidden = true;
    modelElement.append(panMarker);
    modelElement.addEventListener('progress', event => {
      const progress = Math.round(event.detail.totalProgress * 100);
      status.textContent = progress < 100 ? `Loading model… ${progress}%` : 'Preparing 3D view…';
    });
    modelElement.addEventListener('load', () => {
      stage.classList.add('is-ready');
      rotateButton.disabled = false;
      resetButton.disabled = false;
      updateRotation();
    });
    modelElement.addEventListener('error', () => {
      activeSource = undefined;
      stage.classList.remove('is-ready');
      status.textContent = 'The 3D view could not load. You can download the GLB below to view it locally.';
      rotateButton.disabled = true;
      resetButton.disabled = true;
    });
    stage.prepend(modelElement);
    updateRotation();
  }
  async function selectModel(link) {
    activeModelLink = link;
    modelDialog.querySelector('#model-title').textContent = link.dataset.modelTitle;
    modelDialog.querySelector('.model-download').href = link.href;
    initialOrbit = link.dataset.modelOrbit || '35deg 65deg 85%';
    if (!loading) loading = initializeModel().catch(error => { loading = undefined; throw error; });
    await loading;
    // Only the latest selection may update the shared viewer after its import finishes.
    if (activeModelLink !== link) return;
    if (activeSource !== link.href) {
      activeSource = link.href;
      stage.classList.remove('is-ready');
      status.textContent = 'Loading model…';
      rotateButton.disabled = true;
      resetButton.disabled = true;
      modelElement.setAttribute('alt', link.dataset.modelAlt);
      modelElement.cameraOrbit = initialOrbit;
      modelElement.cameraTarget = 'auto auto auto';
      modelElement.fieldOfView = '30deg';
      modelElement.resetTurntableRotation();
      modelElement.src = link.href;
    }
    updateRotation();
  }
  modelLinks.forEach(link => link.addEventListener('click', event => {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    modelDialog.showModal();
    document.body.classList.add('model-open');
    updateRotation();
    selectModel(link).catch(() => {
      stage.classList.remove('is-ready');
      status.textContent = 'The 3D viewer is unavailable. You can download the GLB below.';
    });
  }));
  rotateButton.addEventListener('click', () => { rotationEnabled = !rotationEnabled; updateRotation(); });
  resetButton.addEventListener('click', () => {
    if (!modelElement) return;
    modelElement.cameraOrbit = initialOrbit;
    modelElement.cameraTarget = 'auto auto auto';
    modelElement.fieldOfView = '30deg';
    modelElement.resetTurntableRotation();
    modelElement.jumpCameraToGoal();
  });
  modelDialog.querySelector('.model-close').addEventListener('click', () => modelDialog.close());
  modelDialog.addEventListener('close', () => { document.body.classList.remove('model-open'); updateRotation(); });
  modelDialog.addEventListener('click', event => {
    const bounds = modelDialog.getBoundingClientRect();
    if (event.target === modelDialog && (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom)) modelDialog.close();
  });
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
