# Hallucination Guard frontend

React and Vite, plain CSS. Five screens, each with its own address: `#check`, `#live`, `#batch`, `#report`, `#label`.

```bash
npm install
npm run dev      # http://localhost:5173, needs the API on port 8000
npm run lint
npm test
npm run build
```

| Where | What |
|---|---|
| `src/hg.css` | The design system as delivered: colours (light and dark), type, the page with its ruled margin |
| `src/app.css` | What the app needed on top of it |
| `src/components/ui.jsx` | Shared parts: typeset maths, icons, rows, steps, buttons, fields, bars |
| `src/lib/` | Logic without React, with tests: `maths.js` (find and typeset maths), `check.js` (what a result page says), `stream.js`, `report.js`, `labels.js`, `csv.js` |

Rules worth keeping: green, amber and red only ever mean allow, review and block. A step after a wrong one is
"No new error", never "Verified". Fonts are served from this site, because the production security policy allows no
other source. Label shows no verdict and never sends an answer or a label to the API.
