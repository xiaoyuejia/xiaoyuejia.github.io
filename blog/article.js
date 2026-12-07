// Render the article's preserved TeX with scalable SVG glyphs.
window.MathJax = {
  tex: { inlineMath: [['\\(', '\\)']], displayMath: [['\\[', '\\]']] },
  options: { ignoreHtmlClass: '.*|', processHtmlClass: 'arithmatex' },
  svg: { fontCache: 'global' }
};
const mathLoader = document.createElement('script');
mathLoader.src = 'https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js';
mathLoader.async = true;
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
