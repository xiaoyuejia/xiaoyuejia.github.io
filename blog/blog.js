// Real content remains visible without JavaScript; filters progressively enhance the list.
const filterButtons = [...document.querySelectorAll('[data-blog-filter]')];
if (filterButtons.length) {
  const entries = [...document.querySelectorAll('[data-category]')];
  const empty = document.querySelector('.blog-empty');
  function filterBlog(category) {
    if (!['all', 'poetry', 'learning'].includes(category)) category = 'all';
    filterButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.blogFilter === category)));
    let visible = 0;
    entries.forEach(entry => { entry.hidden = category !== 'all' && entry.dataset.category !== category; if (!entry.hidden) visible++; });
    empty.hidden = visible > 0;
  }
  filterButtons.forEach(button => button.addEventListener('click', () => {
    const category = button.dataset.blogFilter;
    history.replaceState(null, '', category === 'all' ? location.pathname : `#${category}`);
    filterBlog(category);
  }));
  document.querySelectorAll('[data-blog-category-link]').forEach(link => link.addEventListener('click', () => filterBlog(link.dataset.blogCategoryLink)));
  window.addEventListener('hashchange', () => filterBlog(location.hash.slice(1)));
  filterBlog(location.hash.slice(1));
}
