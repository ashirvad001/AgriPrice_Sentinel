# AgriPrice Sentinel dashboard

Run these commands from `dashboard/` with Node.js and npm.

```sh
npm ci
npm run typecheck
npm run lint -- --max-warnings 0
npm run build
```

Use `npm run dev` on port 3001 for development. The build uses Next.js Google Fonts and needs network access to the font service. After building, `npm start` runs the production server on port 3000 by default.

## Backend connection

Set the public variables from the root `.env.example` in `dashboard/.env.local` or the frontend **build** environment. Rebuild after changing them. Only public addresses belong in the browser bundle.

- `NEXT_PUBLIC_API_URL` is the REST base without `/api/v1`. Development defaults to `http://localhost:8000`. Production defaults to the page origin.
- `NEXT_PUBLIC_WS_URL` is the optional WebSocket base without `/ws`. By default the dashboard derives it from REST, including the secure protocol for HTTPS.
- For a shared origin, route `/api/v1/*` and WebSocket upgrades for `/ws/*` to FastAPI. For separate origins, allow the frontend origin in backend CORS settings.

The demo profile is opt-in and in memory. All prices, forecasts and explanations still require an API response. Alerts require a real login. A saved threshold confirms the subscription only. Message delivery depends on separate background services.

## Browser regression tests

Install the Playwright browser once with `npx playwright install chromium`. To use an existing Chrome installation instead, set `PLAYWRIGHT_CHANNEL=chrome`.

```sh
npm run test:e2e
```

Playwright starts its own development server at `127.0.0.1:3101` and intercepts REST and price stream traffic. Keep that port free. To run against the production build, leave both public addresses unset for the build, then set `PLAYWRIGHT_PRODUCTION=1` for the test command. The tests check same-origin URL resolution. They do not send WhatsApp messages or create backend subscriptions.
