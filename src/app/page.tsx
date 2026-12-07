const base = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

/** Static export has no middleware, so `/` redirects to `/vi/` with a meta refresh. */
export default function RootPage() {
  return (
    <html lang="vi">
      <head>
        <meta httpEquiv="refresh" content={`0; url=${base}/vi/`} />
      </head>
      <body>
        <a href={`${base}/vi/`}>ArchLab AI</a>
      </body>
    </html>
  );
}
