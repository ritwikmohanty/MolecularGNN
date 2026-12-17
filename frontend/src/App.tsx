import React, { useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { MotionConfig } from 'framer-motion';
import { Footer, Nav } from './components/Shell';
import { Home } from './pages/Home';
import { Playground } from './pages/Playground';
import { Method } from './pages/Method';

/** New page: start at the top, unless the link targets a section. */
const ScrollReset: React.FC = () => {
  const { pathname, hash } = useLocation();
  useEffect(() => {
    if (hash) {
      document.getElementById(hash.slice(1))?.scrollIntoView();
    } else {
      window.scrollTo(0, 0);
    }
  }, [pathname, hash]);
  return null;
};

const App: React.FC = () => (
  <MotionConfig reducedMotion="user">
    <BrowserRouter>
      <ScrollReset />
      <div className="flex min-h-dvh flex-col">
        <Nav />
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/playground" element={<Playground />} />
          <Route path="/method" element={<Method />} />
          {/* Earlier route names */}
          <Route path="/predict" element={<Navigate to="/playground" replace />} />
          <Route path="/about" element={<Navigate to="/method" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
        <Footer />
      </div>
    </BrowserRouter>
  </MotionConfig>
);

export default App;
