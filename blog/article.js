// Render the article's preserved TeX with scalable SVG glyphs.
// Keep ordinary inline formulas in the text flow. Only formulas wider than
// their containing paragraph need a separate horizontal scrolling region.
function layoutInlineMath() {
  const formulas = [...document.querySelectorAll('span.arithmatex')];
  const widths = formulas.map(element => {
    const svg = element.querySelector('mjx-container > svg');
    const paragraph = element.closest('p, li, h2, h3, h4, td, th') || element.closest('.article-content');
    if (!svg || !paragraph) return false;
    const style = getComputedStyle(paragraph);
    const available = paragraph.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    return svg.getBoundingClientRect().width > available + 1;
  });
  formulas.forEach((element, index) => element.classList.toggle('math-wide', widths[index]));
}
let mathLayoutFrame;
function scheduleMathLayout() {
  cancelAnimationFrame(mathLayoutFrame);
  mathLayoutFrame = requestAnimationFrame(layoutInlineMath);
}
window.MathJax = {
  tex: { inlineMath: [['\\(', '\\)']], displayMath: [['\\[', '\\]']] },
  options: { ignoreHtmlClass: '.*|', processHtmlClass: 'arithmatex' },
  svg: { fontCache: 'global' }
};
const mathLoader = document.createElement('script');
mathLoader.src = 'https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js';
mathLoader.async = true;
mathLoader.addEventListener('load', () => {
  window.MathJax.startup.promise.then(() => {
    scheduleMathLayout();
    document.fonts.ready.then(scheduleMathLayout);
    const article = document.querySelector('.article-content');
    let previousWidth;
    if (article && 'ResizeObserver' in window) {
      new ResizeObserver(entries => {
        const width = entries[0].contentRect.width;
        if (width !== previousWidth) {
          previousWidth = width;
          scheduleMathLayout();
        }
      }).observe(article);
    } else {
      window.addEventListener('resize', scheduleMathLayout);
    }
  });
});
document.head.append(mathLoader);

// Retain diagram source so it can be redrawn when the visitor changes theme.
const diagrams = [...document.querySelectorAll('.mermaid')].map(element => ({ element, source: element.textContent }));
if (diagrams.length) {
  import('https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs').then(({ default: mermaid }) => {
    let rendering = false;
    let pending = false;
    async function renderDiagrams() {
      if (rendering) { pending = true; return; }
      rendering = true;
      try {
        mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: document.documentElement.dataset.theme === 'dark' ? 'dark' : 'neutral', flowchart: { htmlLabels: false, useMaxWidth: true } });
        for (const { element, source } of diagrams) {
          element.textContent = source;
          element.removeAttribute('data-processed');
        }
        await mermaid.run({ nodes: diagrams.map(({ element }) => element) });
      } catch (error) {
        console.error('Diagram rendering failed', error);
        for (const { element, source } of diagrams) element.textContent = source;
      } finally {
        rendering = false;
        if (pending) { pending = false; renderDiagrams(); }
      }
    }
    renderDiagrams();
    new MutationObserver(renderDiagrams).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }).catch(error => console.error('Diagram library could not load', error));
}
