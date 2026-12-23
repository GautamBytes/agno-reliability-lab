/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#111113',
        surface: '#18181B',
        elevated: '#202025',
        border: '#2C2C32',
        brand: '#FF5C35',
        brandInk: '#111113',
        ink: '#FAFAFA',
        muted: '#B4B4BE',
        positive: '#4ADE80',
        destructive: '#F87171',
        caution: '#FBBF24',
      },
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['"SF Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Monaco', 'Consolas', 'monospace'],
      },
      borderRadius: {
        card: '10px',
      },
    },
  },
  plugins: [],
};
