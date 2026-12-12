use std::{cell::RefCell, rc::Rc};

#[derive(Debug, Clone)]
pub struct Storage(Rc<RefCell<Vec<f64>>>);

impl Storage {
    pub fn new(data: Vec<f64>) -> Self {
        Self(Rc::new(RefCell::new(data)))
    }

    pub fn get(&self, i: usize) -> f64 {
        self.0.borrow()[i]
    }

    pub fn set(&self, i: usize, v: f64) {
        self.0.borrow_mut()[i] = v;
    }

    pub fn len(&self) -> usize {
        self.0.borrow().len()
    }

    pub fn to_vec(&self) -> Vec<f64> {
        self.0.borrow().clone()
    }

    pub fn fill_with(&self, f: impl FnMut() -> f64) {
        self.0.borrow_mut().fill_with(f);
    }

    /// Replaces the whole buffer. Panics if the length changes, since views
    /// sharing this storage index into it.
    pub fn replace(&self, data: Vec<f64>) {
        assert_eq!(data.len(), self.len(), "Storage::replace: length mismatch");
        self.0.replace(data);
    }
}
