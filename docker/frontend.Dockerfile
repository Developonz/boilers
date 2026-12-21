FROM node:22-bookworm-slim AS build
WORKDIR /app
COPY predictive_maintenance_dashboard/package.json predictive_maintenance_dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund \
    && if ! node -e 'require("rollup")'; then \
         pkg="@rollup/rollup-linux-$(node -p process.arch)-gnu" \
         && version="$(node -p 'require("rollup/package.json").version')" \
         && archive="$(npm pack --silent "$pkg@$version")" \
         && mkdir -p "node_modules/$pkg" \
         && tar -xf "$archive" --strip-components=1 -C "node_modules/$pkg" \
         && node -e 'require("rollup")'; \
       fi
COPY predictive_maintenance_dashboard/index.html predictive_maintenance_dashboard/vite.config.js predictive_maintenance_dashboard/tsconfig.json ./
COPY predictive_maintenance_dashboard/src ./src
RUN npm run build

FROM node:22-bookworm-slim
WORKDIR /app
COPY --from=build /app/dist ./dist
COPY docker/frontend.mjs .
USER node
CMD ["node", "frontend.mjs"]
