export const API = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
export const WS_API = API.replace(/^http/, 'ws');
