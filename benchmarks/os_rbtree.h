#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdbool.h>

// Textbook Order-Statistic Red-Black Tree (CLRS Ch. 14)
// Supports insert, erase, contains, lower_bound, rank (order_of_key), select (k-th smallest)

#define OSRB_EMPTY UINT32_MAX

typedef struct OSRBNode {
    uint32_t key;
    uint32_t size;
    uint8_t color; // 0 = black, 1 = red
    struct OSRBNode *left, *right, *parent;
} OSRBNode;

typedef struct {
    OSRBNode *root;
    OSRBNode *nil;
    uint32_t size;
} OSRBTree;

static inline void osrb_init(OSRBTree *t) {
    t->nil = (OSRBNode *)calloc(1, sizeof(OSRBNode));
    t->nil->color = 0;
    t->nil->size = 0;
    t->nil->left = t->nil->right = t->nil->parent = t->nil;
    t->root = t->nil;
    t->size = 0;
}

static void osrb_free_sub(OSRBTree *t, OSRBNode *x) {
    if (x == t->nil) return;
    osrb_free_sub(t, x->left);
    osrb_free_sub(t, x->right);
    free(x);
}

static inline void osrb_destroy(OSRBTree *t) {
    osrb_free_sub(t, t->root);
    free(t->nil);
    t->root = t->nil = NULL;
    t->size = 0;
}

static inline size_t osrb_memory_bytes(const OSRBTree *t) {
    return (size_t)(t->size + 1) * sizeof(OSRBNode);
}

static inline void osrb_left_rotate(OSRBTree *t, OSRBNode *x) {
    OSRBNode *y = x->right;
    x->right = y->left;
    if (y->left != t->nil) y->left->parent = x;
    y->parent = x->parent;
    if (x->parent == t->nil) t->root = y;
    else if (x == x->parent->left) x->parent->left = y;
    else x->parent->right = y;
    y->left = x;
    x->parent = y;
    y->size = x->size;
    x->size = x->left->size + x->right->size + 1;
}

static inline void osrb_right_rotate(OSRBTree *t, OSRBNode *y) {
    OSRBNode *x = y->left;
    y->left = x->right;
    if (x->right != t->nil) x->right->parent = y;
    x->parent = y->parent;
    if (y->parent == t->nil) t->root = x;
    else if (y == y->parent->right) y->parent->right = x;
    else y->parent->left = x;
    x->right = y;
    y->parent = x;
    x->size = y->size;
    y->size = y->left->size + y->right->size + 1;
}

static inline bool osrb_contains(const OSRBTree *t, uint32_t key) {
    OSRBNode *x = t->root;
    while (x != t->nil) {
        if (key == x->key) return true;
        x = (key < x->key) ? x->left : x->right;
    }
    return false;
}

static inline uint32_t osrb_lower_bound(const OSRBTree *t, uint32_t key) {
    OSRBNode *x = t->root;
    uint32_t res = OSRB_EMPTY;
    while (x != t->nil) {
        if (x->key >= key) {
            res = x->key;
            x = x->left;
        } else {
            x = x->right;
        }
    }
    return res;
}

static inline uint32_t osrb_rank(const OSRBTree *t, uint32_t key) {
    OSRBNode *x = t->root;
    uint32_t r = 0;
    while (x != t->nil) {
        if (key <= x->key) {
            x = x->left;
        } else {
            r += x->left->size + 1;
            x = x->right;
        }
    }
    return r;
}

static inline uint32_t osrb_select(const OSRBTree *t, uint32_t k) {
    if (k >= t->size) return OSRB_EMPTY;
    OSRBNode *x = t->root;
    while (x != t->nil) {
        uint32_t ls = x->left->size;
        if (k == ls) return x->key;
        if (k < ls) x = x->left;
        else { k -= ls + 1; x = x->right; }
    }
    return OSRB_EMPTY;
}

static inline bool osrb_insert(OSRBTree *t, uint32_t key) {
    OSRBNode *y = t->nil;
    OSRBNode *x = t->root;
    while (x != t->nil) {
        y = x;
        if (key == x->key) return false;
        x = (key < x->key) ? x->left : x->right;
    }
    OSRBNode *z = (OSRBNode *)malloc(sizeof(OSRBNode));
    z->key = key;
    z->size = 1;
    z->color = 1;
    z->left = z->right = t->nil;
    z->parent = y;
    if (y == t->nil) t->root = z;
    else if (key < y->key) y->left = z;
    else y->right = z;

    for (OSRBNode *p = y; p != t->nil; p = p->parent) p->size++;
    t->size++;

    while (z->parent->color == 1) {
        if (z->parent == z->parent->parent->left) {
            OSRBNode *u = z->parent->parent->right;
            if (u->color == 1) {
                z->parent->color = 0; u->color = 0; z->parent->parent->color = 1;
                z = z->parent->parent;
            } else {
                if (z == z->parent->right) { z = z->parent; osrb_left_rotate(t, z); }
                z->parent->color = 0; z->parent->parent->color = 1;
                osrb_right_rotate(t, z->parent->parent);
            }
        } else {
            OSRBNode *u = z->parent->parent->left;
            if (u->color == 1) {
                z->parent->color = 0; u->color = 0; z->parent->parent->color = 1;
                z = z->parent->parent;
            } else {
                if (z == z->parent->left) { z = z->parent; osrb_right_rotate(t, z); }
                z->parent->color = 0; z->parent->parent->color = 1;
                osrb_left_rotate(t, z->parent->parent);
            }
        }
    }
    t->root->color = 0;
    return true;
}

static inline void osrb_transplant(OSRBTree *t, OSRBNode *u, OSRBNode *v) {
    if (u->parent == t->nil) t->root = v;
    else if (u == u->parent->left) u->parent->left = v;
    else u->parent->right = v;
    v->parent = u->parent;
}

static inline bool osrb_erase(OSRBTree *t, uint32_t key) {
    OSRBNode *z = t->root;
    while (z != t->nil && z->key != key) {
        z = (key < z->key) ? z->left : z->right;
    }
    if (z == t->nil) return false;

    OSRBNode *y = z;
    uint8_t y_orig_color = y->color;
    OSRBNode *x;
    OSRBNode *fix_size_from;

    if (z->left == t->nil) {
        x = z->right;
        fix_size_from = z->parent;
        osrb_transplant(t, z, z->right);
    } else if (z->right == t->nil) {
        x = z->left;
        fix_size_from = z->parent;
        osrb_transplant(t, z, z->left);
    } else {
        y = z->right;
        while (y->left != t->nil) y = y->left;
        y_orig_color = y->color;
        x = y->right;
        if (y->parent == z) {
            x->parent = y;
            fix_size_from = y;
        } else {
            fix_size_from = y->parent;
            osrb_transplant(t, y, y->right);
            y->right = z->right;
            y->right->parent = y;
        }
        osrb_transplant(t, z, y);
        y->left = z->left;
        y->left->parent = y;
        y->color = z->color;
    }
    free(z);
    t->size--;

    for (OSRBNode *p = fix_size_from; p != t->nil; p = p->parent) {
        p->size = p->left->size + p->right->size + 1;
    }

    if (y_orig_color == 0) {
        while (x != t->root && x->color == 0) {
            if (x == x->parent->left) {
                OSRBNode *w = x->parent->right;
                if (w->color == 1) {
                    w->color = 0; x->parent->color = 1; osrb_left_rotate(t, x->parent); w = x->parent->right;
                }
                if (w->left->color == 0 && w->right->color == 0) {
                    w->color = 1; x = x->parent;
                } else {
                    if (w->right->color == 0) {
                        w->left->color = 0; w->color = 1; osrb_right_rotate(t, w); w = x->parent->right;
                    }
                    w->color = x->parent->color; x->parent->color = 0; w->right->color = 0;
                    osrb_left_rotate(t, x->parent); x = t->root;
                }
            } else {
                OSRBNode *w = x->parent->left;
                if (w->color == 1) {
                    w->color = 0; x->parent->color = 1; osrb_right_rotate(t, x->parent); w = x->parent->left;
                }
                if (w->right->color == 0 && w->left->color == 0) {
                    w->color = 1; x = x->parent;
                } else {
                    if (w->left->color == 0) {
                        w->right->color = 0; w->color = 1; osrb_left_rotate(t, w); w = x->parent->left;
                    }
                    w->color = x->parent->color; x->parent->color = 0; w->left->color = 0;
                    osrb_right_rotate(t, x->parent); x = t->root;
                }
            }
        }
        x->color = 0;
    }
    return true;
}
