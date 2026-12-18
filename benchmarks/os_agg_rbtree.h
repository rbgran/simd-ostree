#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdbool.h>

// Augmented CLRS Order-Statistic + 64-Bit Range-Sum Red-Black Tree Baseline
#define AGGRB_EMPTY UINT32_MAX

typedef struct AggRBNode {
    uint32_t key;
    uint32_t size;
    int64_t  val;
    int64_t  sub_sum;
    uint8_t  color;
    struct AggRBNode *left, *right, *parent;
} AggRBNode;

typedef struct {
    AggRBNode *root;
    AggRBNode *nil;
    uint32_t size;
} AggRBTree;

static inline void aggrb_init(AggRBTree *t) {
    t->nil = (AggRBNode *)calloc(1, sizeof(AggRBNode));
    t->nil->left = t->nil->right = t->nil->parent = t->nil;
    t->root = t->nil;
    t->size = 0;
}

static void aggrb_free_sub(AggRBTree *t, AggRBNode *x) {
    if (x == t->nil) return;
    aggrb_free_sub(t, x->left);
    aggrb_free_sub(t, x->right);
    free(x);
}

static inline void aggrb_destroy(AggRBTree *t) {
    aggrb_free_sub(t, t->root);
    free(t->nil);
    t->root = t->nil = NULL;
    t->size = 0;
}

static inline size_t aggrb_memory_bytes(const AggRBTree *t) {
    return (size_t)(t->size + 1) * sizeof(AggRBNode);
}

static inline void aggrb_pull(AggRBNode *x) {
    x->size = x->left->size + x->right->size + 1;
    x->sub_sum = x->left->sub_sum + x->right->sub_sum + x->val;
}

static inline void aggrb_left_rotate(AggRBTree *t, AggRBNode *x) {
    AggRBNode *y = x->right;
    x->right = y->left;
    if (y->left != t->nil) y->left->parent = x;
    y->parent = x->parent;
    if (x->parent == t->nil) t->root = y;
    else if (x == x->parent->left) x->parent->left = y;
    else x->parent->right = y;
    y->left = x;
    x->parent = y;
    y->size = x->size;
    y->sub_sum = x->sub_sum;
    aggrb_pull(x);
}

static inline void aggrb_right_rotate(AggRBTree *t, AggRBNode *y) {
    AggRBNode *x = y->left;
    y->left = x->right;
    if (x->right != t->nil) x->right->parent = y;
    x->parent = y->parent;
    if (y->parent == t->nil) t->root = x;
    else if (y == y->parent->right) y->parent->right = x;
    else y->parent->left = x;
    x->right = y;
    y->parent = x;
    x->size = y->size;
    x->sub_sum = y->sub_sum;
    aggrb_pull(y);
}

static inline bool aggrb_get(const AggRBTree *t, uint32_t key, int64_t *out_val) {
    AggRBNode *x = t->root;
    while (x != t->nil) {
        if (key == x->key) { if (out_val) *out_val = x->val; return true; }
        x = (key < x->key) ? x->left : x->right;
    }
    return false;
}

static inline uint32_t aggrb_rank(const AggRBTree *t, uint32_t key) {
    AggRBNode *x = t->root;
    uint32_t r = 0;
    while (x != t->nil) {
        if (key <= x->key) x = x->left;
        else { r += x->left->size + 1; x = x->right; }
    }
    return r;
}

static inline uint32_t aggrb_select(const AggRBTree *t, uint32_t k) {
    if (k >= t->size) return AGGRB_EMPTY;
    AggRBNode *x = t->root;
    while (x != t->nil) {
        uint32_t ls = x->left->size;
        if (k == ls) return x->key;
        if (k < ls) x = x->left;
        else { k -= ls + 1; x = x->right; }
    }
    return AGGRB_EMPTY;
}

static inline int64_t aggrb_prefix_sum(const AggRBTree *t, uint32_t key) {
    AggRBNode *x = t->root;
    int64_t s = 0;
    while (x != t->nil) {
        if (key <= x->key) x = x->left;
        else { s += x->left->sub_sum + x->val; x = x->right; }
    }
    return s;
}

static inline int64_t aggrb_range_sum(const AggRBTree *t, uint32_t lo, uint32_t hi) {
    if (lo >= hi) return 0;
    return aggrb_prefix_sum(t, hi) - aggrb_prefix_sum(t, lo);
}

static inline bool aggrb_update(AggRBTree *t, uint32_t key, int64_t new_val) {
    AggRBNode *x = t->root;
    while (x != t->nil && x->key != key) x = (key < x->key) ? x->left : x->right;
    if (x == t->nil) return false;
    int64_t delta = new_val - x->val;
    x->val = new_val;
    for (AggRBNode *p = x; p != t->nil; p = p->parent) p->sub_sum += delta;
    return true;
}

static inline bool aggrb_insert(AggRBTree *t, uint32_t key, int64_t val) {
    AggRBNode *y = t->nil, *x = t->root;
    while (x != t->nil) {
        y = x;
        if (key == x->key) return false;
        x = (key < x->key) ? x->left : x->right;
    }
    AggRBNode *z = (AggRBNode *)malloc(sizeof(AggRBNode));
    z->key = key; z->val = val; z->sub_sum = val; z->size = 1; z->color = 1;
    z->left = z->right = t->nil; z->parent = y;
    if (y == t->nil) t->root = z;
    else if (key < y->key) y->left = z;
    else y->right = z;

    for (AggRBNode *p = y; p != t->nil; p = p->parent) { p->size++; p->sub_sum += val; }
    t->size++;

    while (z->parent->color == 1) {
        if (z->parent == z->parent->parent->left) {
            AggRBNode *u = z->parent->parent->right;
            if (u->color == 1) {
                z->parent->color = 0; u->color = 0; z->parent->parent->color = 1; z = z->parent->parent;
            } else {
                if (z == z->parent->right) { z = z->parent; aggrb_left_rotate(t, z); }
                z->parent->color = 0; z->parent->parent->color = 1; aggrb_right_rotate(t, z->parent->parent);
            }
        } else {
            AggRBNode *u = z->parent->parent->left;
            if (u->color == 1) {
                z->parent->color = 0; u->color = 0; z->parent->parent->color = 1; z = z->parent->parent;
            } else {
                if (z == z->parent->left) { z = z->parent; aggrb_right_rotate(t, z); }
                z->parent->color = 0; z->parent->parent->color = 1; aggrb_left_rotate(t, z->parent->parent);
            }
        }
    }
    t->root->color = 0;
    return true;
}

static inline void aggrb_transplant(AggRBTree *t, AggRBNode *u, AggRBNode *v) {
    if (u->parent == t->nil) t->root = v;
    else if (u == u->parent->left) u->parent->left = v;
    else u->parent->right = v;
    v->parent = u->parent;
}

static inline bool aggrb_erase(AggRBTree *t, uint32_t key) {
    AggRBNode *z = t->root;
    while (z != t->nil && z->key != key) z = (key < z->key) ? z->left : z->right;
    if (z == t->nil) return false;

    AggRBNode *y = z, *x, *fix_from;
    uint8_t y_orig_color = y->color;
    if (z->left == t->nil) {
        x = z->right; fix_from = z->parent; aggrb_transplant(t, z, z->right);
    } else if (z->right == t->nil) {
        x = z->left; fix_from = z->parent; aggrb_transplant(t, z, z->left);
    } else {
        y = z->right;
        while (y->left != t->nil) y = y->left;
        y_orig_color = y->color;
        x = y->right;
        if (y->parent == z) { x->parent = y; fix_from = y; }
        else {
            fix_from = y->parent;
            aggrb_transplant(t, y, y->right);
            y->right = z->right; y->right->parent = y;
        }
        aggrb_transplant(t, z, y);
        y->left = z->left; y->left->parent = y;
        y->color = z->color;
    }
    free(z);
    t->size--;
    for (AggRBNode *p = fix_from; p != t->nil; p = p->parent) aggrb_pull(p);

    if (y_orig_color == 0) {
        while (x != t->root && x->color == 0) {
            if (x == x->parent->left) {
                AggRBNode *w = x->parent->right;
                if (w->color == 1) { w->color = 0; x->parent->color = 1; aggrb_left_rotate(t, x->parent); w = x->parent->right; }
                if (w->left->color == 0 && w->right->color == 0) { w->color = 1; x = x->parent; }
                else {
                    if (w->right->color == 0) { w->left->color = 0; w->color = 1; aggrb_right_rotate(t, w); w = x->parent->right; }
                    w->color = x->parent->color; x->parent->color = 0; w->right->color = 0; aggrb_left_rotate(t, x->parent); x = t->root;
                }
            } else {
                AggRBNode *w = x->parent->left;
                if (w->color == 1) { w->color = 0; x->parent->color = 1; aggrb_right_rotate(t, x->parent); w = x->parent->left; }
                if (w->right->color == 0 && w->left->color == 0) { w->color = 1; x = x->parent; }
                else {
                    if (w->left->color == 0) { w->right->color = 0; w->color = 1; aggrb_left_rotate(t, w); w = x->parent->left; }
                    w->color = x->parent->color; x->parent->color = 0; w->left->color = 0; aggrb_right_rotate(t, x->parent); x = t->root;
                }
            }
        }
        x->color = 0;
    }
    return true;
}
