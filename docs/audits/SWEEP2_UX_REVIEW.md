# Sweep 2 report review

## Browser findings

- The report and filename now appear at full opacity on first render. A 390 × 844 test checks a long filename, document analysis, reference comparison, width and axe results. The navigation wraps into two rows on mobile. Route changes return to the top immediately.
- The graph selector provides keyboard access to displayed node connections. The list distinguishes directed edges, undirected edges and self-loops. The circular layout shows only the bounded excerpt. Shortest-path coverage and source count describe the separate calculation.
- The tensor view separates full or sampled non-finite counts from distribution percentages and identifies matrix method, population and unavailable spectra. Critical findings precede scores and link to recommendations. Very small nonzero values use scientific notation. The spectrum now shows up to 24 reported values.
- Document reports show extraction limits, empty text, duplicate lines and replacement characters. Counts describe extracted content. The shared Prism terminal summary reports partial text, path coverage and tensor checks.
- Leaving a pending analysis aborts the browser request and prevents stale navigation. Server computation may continue.

## Evidence

The four browser scenarios used the local API with synthetic uploads, with axe scoped to main content on the tested report states. The mobile case also passed four consecutive repeats. Automated checks do not cover screen readers, every browser, every data shape or every color configuration.

| Network focus | Matrix diagnostics | Mobile reference |
| --- | --- | --- |
| [Graph screenshot](images/sweep2/graph.webp) | [Tensor screenshot](images/sweep2/tensor.webp) | [Mobile screenshot](images/sweep2/report-mobile.webp) |

The screenshots are WebP versions of Playwright captures. The original PNG files are generated in frontend/test-results on a browser run.
