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
