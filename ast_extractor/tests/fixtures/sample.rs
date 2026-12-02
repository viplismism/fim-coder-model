use std::fmt;

/// A constant.
pub const MAX: usize = 10;

static GREETING: &str = "hi";

pub struct Point {
    x: i32,
    y: i32,
}

enum Shape {
    Circle,
    Square,
}

type Pair = (i32, i32);

fn add(a: i32, b: i32) -> i32 {
    a + b
}

impl Point {
    fn new(x: i32, y: i32) -> Self {
        Point { x, y }
    }
}

trait Area {
    fn area(&self) -> f64;

    fn describe(&self) -> String {
        String::from("shape")
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.x, self.y)
    }
}

mod inner {
    pub fn helper() {}
}
