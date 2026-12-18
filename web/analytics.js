// The same tennisshots.net GA4 web stream as the classifier, so a visit that crosses both tabs
// stays one session; reports tell the sites apart by Hostname. Only collect on the published site.
const measurementId = 'G-SQC0M9VNGR';
if (import.meta.env.PROD && window.location.origin === 'https://highlights.tennisshots.net') {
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
