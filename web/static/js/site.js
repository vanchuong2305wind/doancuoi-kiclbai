const PAGES = [
  { id: 'overview', label: 'Tổng quan', href: '/' },
  { id: 'pipeline', label: 'Kiến trúc 6 giai đoạn', href: '/static/pages/pipeline.html' },
  { id: 'demo', label: 'Demo suy luận', href: '/static/pages/demo.html' },
  { id: 'report', label: 'Đối chiếu v2–v4', href: '/static/pages/report.html' },
  { id: 'figures', label: '6 Biểu đồ', href: '/static/pages/figures.html' },
  { id: 'synthesis', label: 'Báo cáo &amp; Q&amp;A', href: '/static/pages/synthesis.html' },
];

const activePage = document.querySelector('main').dataset.page;

function redirectLegacyLink() {
  if (activePage !== 'overview') return false;
  const hash = window.location.hash === '#errors' ? '#overview' : window.location.hash;
  const target = PAGES.find(({ id }) => hash === `#${id}`);
  if (!target) return false;
  window.location.replace(target.href + window.location.search);
  return true;
}

function renderSiteLayout() {
  const header = document.querySelector('.site-header');
  const footer = document.querySelector('.site-footer');
  header.innerHTML = `
    <div class="container header-inner">
      <a class="brand-lockup" href="/">
        <span class="hanko-seal" aria-hidden="true">ĐỒ<br />ÁN</span>
        <span>ScratchLLM · Track B</span>
      </a>
      <button type="button" id="mobile-nav-toggle" class="nav-toggle"
        aria-expanded="false" aria-controls="primary-nav">
        <span class="ico ico-layers" aria-hidden="true"></span>
        <span>Danh mục</span>
      </button>
      <nav aria-label="Điều hướng chính">
        <ul id="primary-nav" class="nav-links">
          ${PAGES.map(({ id, label, href }) => `
            <li><a href="${href}"${id === activePage ? ' aria-current="page"' : ''}>${label}</a></li>
          `).join('')}
        </ul>
      </nav>
    </div>
  `;

  footer.innerHTML = `
    <div class="container footer-inner">
      <div><strong>ScratchLLM Track B: Alignment &amp; Safety</strong> — Văn Chương Nguyễn</div>
      <div>
        Mã nguồn
        <a href="https://github.com/vanchuong2305wind/doancuoi-kiclbai" target="_blank" rel="noopener noreferrer">
          github.com/vanchuong2305wind/doancuoi-kiclbai
        </a>
      </div>
    </div>
  `;

  const navButton = header.querySelector('#mobile-nav-toggle');
  const nav = header.querySelector('#primary-nav');

  function setMenuOpen(open) {
    nav.classList.toggle('is-open', open);
    navButton.setAttribute('aria-expanded', String(open));
  }

  navButton.addEventListener('click', () => setMenuOpen(!nav.classList.contains('is-open')));
  nav.addEventListener('click', (event) => {
    if (event.target.closest('a')) setMenuOpen(false);
  });
  header.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || !nav.classList.contains('is-open')) return;
    setMenuOpen(false);
    navButton.focus();
  });
}

if (!redirectLegacyLink()) {
  renderSiteLayout();
  window.addEventListener('hashchange', redirectLegacyLink);
}
