//! Document outline (bookmarks/table of contents), flattened for display.

/// Raw tree node as extracted from the PDF.
#[derive(Debug, Clone, PartialEq)]
pub struct OutlineNode {
    pub title: String,
    pub page: usize,
    pub children: Vec<OutlineNode>,
}

/// Flat display row: depth + title + target page.
#[derive(Debug, Clone, PartialEq)]
pub struct OutlineItem {
    pub depth: usize,
    pub title: String,
    pub page: usize,
}

/// Flatten a bookmark tree depth-first, preserving order.
/// Untitled nodes fall back to "page N+1". Cycles are impossible in a
/// tree, but depth is capped defensively by the caller's extractor.
pub fn flatten(nodes: &[OutlineNode]) -> Vec<OutlineItem> {
    let mut out = Vec::new();
    // Explicit stack keeps deep trees off the call stack.
    let mut stack: Vec<(usize, &[OutlineNode])> = Vec::new();
    // Seed with root level, reversed so the first child pops first.
    for node in nodes.iter().rev() {
        stack.push((0, std::slice::from_ref(node)));
    }
    while let Some((depth, siblings)) = stack.pop() {
        for node in siblings {
            let title = if node.title.trim().is_empty() {
                format!("page {}", node.page + 1)
            } else {
                node.title.clone()
            };
            out.push(OutlineItem {
                depth,
                title,
                page: node.page,
            });
            if !node.children.is_empty() {
                stack.push((depth + 1, &node.children));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(title: &str, page: usize, children: Vec<OutlineNode>) -> OutlineNode {
        OutlineNode {
            title: title.into(),
            page,
            children,
        }
    }

    #[test]
    fn flattens_nested_tree_in_order() {
        let tree = vec![
            node(
                "Intro",
                0,
                vec![node("History", 1, vec![]), node("Goals", 3, vec![])],
            ),
            node("", 7, vec![]),
            node("Methods", 9, vec![node("Setup", 10, vec![])]),
        ];
        let flat = flatten(&tree);
        let titles: Vec<&str> = flat.iter().map(|i| i.title.as_str()).collect();
        assert_eq!(
            titles,
            ["Intro", "History", "Goals", "page 8", "Methods", "Setup"]
        );
        let depths: Vec<usize> = flat.iter().map(|i| i.depth).collect();
        assert_eq!(depths, [0, 1, 1, 0, 0, 1]);
        assert_eq!(flat[2].page, 3);
    }

    #[test]
    fn empty_tree_flattens_to_empty() {
        assert!(flatten(&[]).is_empty());
    }
}
