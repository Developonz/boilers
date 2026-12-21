FROM node:22-bookworm-slim AS build
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund \
    && if ! node -e 'require("rollup")'; then \
         pkg="@rollup/rollup-linux-$(node -p process.arch)-gnu" \
         && version="$(node -p 'require("rollup/package.json").version')" \
         && archive="$(npm pack --silent "$pkg@$version")" \
         && mkdir -p "node_modules/$pkg" \
         && tar -xf "$archive" --strip-components=1 -C "node_modules/$pkg" \
         && node -e 'require("rollup")'; \
       fi
COPY frontend/index.html frontend/vite.config.js frontend/tsconfig.json ./
COPY frontend/src ./src
RUN npm run build

FROM node:22-bookworm-slim
WORKDIR /app
COPY --from=build /app/dist ./dist
COPY frontend/frontend.mjs .
USER node
CMD ["node", "frontend.mjs"]
