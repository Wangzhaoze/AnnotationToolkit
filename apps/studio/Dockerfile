FROM node:20-alpine AS build

ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG http_proxy
ARG https_proxy
ARG NO_PROXY
ARG no_proxy

WORKDIR /workspace/apps/studio
COPY apps/studio/package*.json ./
RUN npm ci --no-audit --no-fund || npm install --no-audit --no-fund
COPY apps/studio /workspace/apps/studio
RUN npm run typecheck && npm run build

FROM nginx:1.27-alpine
# The nginx entrypoint fills ${STUDIO_*} into the template at start-up.
ENV STUDIO_NAME=main STUDIO_PRESET=review STUDIO_PEERS=
COPY apps/studio/nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=build /workspace/apps/studio/dist /usr/share/nginx/html
EXPOSE 80
