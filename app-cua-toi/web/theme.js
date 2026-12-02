(() => {
  let theme = 'light';
  try {
    theme = localStorage.getItem('retention-theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    document.documentElement.dataset.nav = localStorage.getItem('retention-nav') || 'expanded';
  } catch { /* Preferences are optional when storage is restricted. */ }
  document.documentElement.dataset.bsTheme = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.style.colorScheme = theme === 'dark' ? 'dark' : 'light';
})();
