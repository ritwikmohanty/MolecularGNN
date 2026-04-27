import React from 'react';
import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom';
import { FlaskConical } from 'lucide-react';
import { Home } from './pages/Home';
import { Predict } from './pages/Predict';
import { About } from './pages/About';

import { Navbar } from './components/Navbar';

const App: React.FC = () => (
 <BrowserRouter>
 <Navbar />
 <Routes>
 <Route path="/" element={<Home />} />
 <Route path="/predict" element={<Predict />} />
 <Route path="/about" element={<About />} />
 </Routes>
 </BrowserRouter>
);

export default App;
