manifest {
    apiVersion = 2,
    name = "Craft and Deposit Pipeline",
    version = "1.0",
    author = "ArtisanOps",
    description = "Verify, craft, and bank finished goods using acquire and BankPlan.",
    category = "Economy",
    tags = { "acquire", "craft", "banking", "pipeline" },
    settings = {
        product = { type = "string", default = "Bronze bar", label = "Product to craft" },
        count = { type = "number", default = 10, min = 1, max = 28, label = "Batch count" },
        allowTeleports = { type = "boolean", default = true, label = "Allow teleports" },
    },
    capabilities = {},
}

local stage = "Planning"
local craftedHeld = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local product = api.settings.str("product", "Bronze bar")
        local count = api.settings.num("count", 10)
        local opts = {
            method = "craft",
            allow_bank_fetch = true,
            allow_teleports = api.settings.bool("allowTeleports", true),
        }
        local plan = api.can_acquire(product, count, opts)
        if not plan.ok then
            api.stop("Craft plan unavailable: " .. (plan.reason or plan.status))
        end
        stage = "Crafting"
        local res = api.acquire(product, count, opts)
        craftedHeld = res.held
        stage = "Banking"
        api.walk.nearestBank()
        api.wait()
        local opened = api.bank.openNearest()
        if opened.status == "done" then
            api.bank.depositAll()
            api.bank.close()
        end
        stage = "Done"
        api.stop(string.format("Crafted and banked %d %s", craftedHeld, product))
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(26, 20, 14, 0.82)"
        ctx:fillRect(10, 10, 232, 46)
        ctx.fillStyle = "#f2b866"
        ctx.font = "12px sans-serif"
        ctx:fillText("Pipeline stage: " .. stage, 18, 28)
        ctx.fillStyle = "#ffffff"
        ctx:fillText("Crafted held: " .. tostring(craftedHeld), 18, 46)
    end,
}
