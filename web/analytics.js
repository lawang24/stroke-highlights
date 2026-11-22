// Share the Personal Website GA4 stream; only collect on the published site.
const measurementId = 'G-6HQ3HT02XW';
if (import.meta.env.PROD && window.location.origin === 'https://lawang24.github.io'
    && window.location.pathname.startsWith('/stroke-highlights/')) {
  window.dataLayer = window.dataLayer || [];
  function gtag() { window.dataLayer.push(arguments); }
  gtag('js', new Date());
  gtag('config', measurementId, {
    allow_google_signals: false,
    allow_ad_personalization_signals: false,
    // Exclude query strings and fragments from the page URL.
    page_location: window.location.origin + window.location.pathname,
  });
  const script = document.createElement('script');
  script.async = true;
  script.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;
  document.head.appendChild(script);
}
