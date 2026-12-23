manifest {
    apiVersion = 2,
    name = "Auto Supply Fetcher",
    version = "1.0",
    author = "Quartermaster",
    description = "Acquire an item automatically via bank, shop, ground, gather, or craft.",
    category = "Economy",
    tags = { "acquire", "auto", "supplies" },
    settings = {
        item = { type = "string", default = "Rope", label = "Item name" },
        quantity = { type = "number", default = 2, min = 1, max = 500, label = "Quantity" },
        allowTeleports = { type = "boolean", default = true, label = "Allow teleports" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local item = api.settings.str("item", "Rope")
        local qty = api.settings.num("quantity", 2)
        local receipt = api.acquire(item, qty, {
            method = "auto",
            allow_teleports = api.settings.bool("allowTeleports", true),
            allow_bank_fetch = true,
        })
        api.log(
            "Acquire status:", receipt.status,
            "ok:", receipt.ok,
            "complete:", receipt.complete,
            "held:", receipt.held,
            "steps:", receipt.steps,
            "trips:", receipt.trips,
            "coins:", receipt.coins
        )
        if not receipt.ok then
            api.stop("Acquire failed: " .. (receipt.reason or receipt.status))
        end
        api.stop("Acquired " .. tostring(receipt.held) .. "x " .. item)
    end,
}
