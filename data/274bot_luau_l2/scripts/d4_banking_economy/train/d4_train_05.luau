manifest {
    apiVersion = 2,
    name = "Craft Recipe Dry-Run",
    version = "1.0",
    author = "RecipeAudit",
    description = "Inspect whether an item can be crafted from banked materials before committing.",
    category = "Economy",
    tags = { "acquire", "craft", "dry-run" },
    settings = {
        product = { type = "string", default = "Iron dagger", label = "Crafted item" },
        amount = { type = "number", default = 5, min = 1, max = 100, label = "Target count" },
        useBank = { type = "boolean", default = true, label = "Allow bank fetch" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local product = api.settings.str("product", "Iron dagger")
        local amount = api.settings.num("amount", 5)
        local plan = api.can_acquire(product, amount, {
            method = "craft",
            allow_bank_fetch = api.settings.bool("useBank", true),
            allow_teleports = false,
        })
        if plan.ok then
            api.log("Craft feasible:", product, "steps:", plan.steps, "coins:", plan.coins, "complete:", plan.complete)
            api.stop("Plan ready for " .. product)
        else
            api.log("Craft blocked:", plan.status, "reason:", plan.reason)
            api.stop("Cannot craft " .. product)
        end
    end,
}
