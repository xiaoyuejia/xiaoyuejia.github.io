// Category and year filters progressively enhance a complete static article list.
const filterButtons = [...document.querySelectorAll('[data-blog-filter]')];
if (filterButtons.length) {
  const entries = [...document.querySelectorAll('[data-category]')];
  const yearButtons = [...document.querySelectorAll('[data-blog-year]')];
  const years = document.querySelector('.blog-years');
  const empty = document.querySelector('.blog-empty');
  const count = document.querySelector('.blog-result-count');
  const validYears = ['all', '2024', '2023', '2022'];
  let category = 'all';
  let year = 'all';
  function readLocation() {
    category = ['poetry', 'learning'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'all';
    const requestedYear = new URLSearchParams(location.search).get('year');
    year = category !== 'learning' && validYears.includes(requestedYear) ? requestedYear : 'all';
  }
  function render() {
    filterButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.blogFilter === category)));
    yearButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.blogYear === year)));
    let visible = 0;
    entries.forEach(entry => {
      entry.hidden = (category !== 'all' && entry.dataset.category !== category) || (year !== 'all' && entry.dataset.year !== year);
      if (!entry.hidden) visible++;
    });
    years.hidden = category === 'learning';
    empty.hidden = visible > 0;
    count.textContent = `${year === 'all' ? '共' : `${year} 年手稿 ·`} ${visible} 篇（组）`;
  }
  function saveLocation() {
    const url = new URL(location.href);
    if (year === 'all') url.searchParams.delete('year');
    else url.searchParams.set('year', year);
    url.hash = category === 'all' ? '' : category;
    history.replaceState(null, '', url.pathname + url.search + url.hash);
  }
  filterButtons.forEach(button => button.addEventListener('click', () => {
    category = button.dataset.blogFilter;
    if (category === 'learning') year = 'all';
    saveLocation(); render();
  }));
  yearButtons.forEach(button => button.addEventListener('click', () => {
    year = button.dataset.blogYear;
    saveLocation(); render();
  }));
  document.querySelectorAll('[data-blog-category-link]').forEach(link => link.addEventListener('click', event => {
    event.preventDefault(); category = link.dataset.blogCategoryLink; if (category === 'learning') year = 'all'; saveLocation(); render();
  }));
  window.addEventListener('hashchange', () => { readLocation(); render(); });
  window.addEventListener('popstate', () => { readLocation(); render(); });
  readLocation(); render();
}
